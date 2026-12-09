"""Run one recommender notebook on serverless (environment version 6 in the run spec), print its result.

Run locally from the repository root, with the 'ucu' CLI profile logged in:
    python recommender/tools/run.py 01_split
    python recommender/tools/run.py 03_als max_train_users=50000      # widget values
    python recommender/tools/run.py 03_als --no-wait                  # submit only, print run id
"""

import json
import subprocess
import sys
import time

from deploy import CLI, ENV_VERSION, PROFILE, WORKSPACE_DIR


def databricks_json(*args):
    result = subprocess.run([CLI, *args, '-p', PROFILE, '-o', 'json'], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f'databricks {" ".join(args[:2])} failed:\n{result.stderr or result.stdout}')
    return json.loads(result.stdout)


def submit(name, widgets):
    spec = {
        'run_name': f'cinematch-recommender-{name}',
        'environments': [{'environment_key': 'serverless_v6',
                          'spec': {'environment_version': ENV_VERSION}}],
        'tasks': [{'task_key': 'main', 'environment_key': 'serverless_v6',
                   'notebook_task': {'notebook_path': f'{WORKSPACE_DIR}/{name}', 'source': 'WORKSPACE',
                                     'base_parameters': widgets}}],
    }
    return databricks_json('jobs', 'submit', '--no-wait', '--json', json.dumps(spec))['run_id']


def wait_and_report(run_id):
    while True:
        run = databricks_json('jobs', 'get-run', str(run_id))
        state = run['state']
        if state.get('life_cycle_state') in ('TERMINATED', 'SKIPPED', 'INTERNAL_ERROR'):
            break
        print(time.strftime('%H:%M:%S'), state.get('life_cycle_state'), flush=True)
        time.sleep(30)
    task = run['tasks'][0]
    seconds = round((task.get('end_time', 0) - task.get('start_time', 0)) / 1000)
    print(f"run {run_id}: {state.get('result_state')} after {seconds}s {state.get('state_message', '')}")
    output = databricks_json('jobs', 'get-run-output', str(task['run_id']))
    if output.get('error'):
        print('ERROR:', output['error'])
        print(output.get('error_trace', '')[-4000:])
    result = (output.get('notebook_output') or {}).get('result')
    if result:
        try:
            print(json.dumps(json.loads(result), indent=2))
        except ValueError:
            print(result)
    return state.get('result_state') == 'SUCCESS'


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--no-wait']
    if not args:
        sys.exit(__doc__)
    notebook = args[0]
    widgets = dict(a.split('=', 1) for a in args[1:])
    run_id = submit(notebook, widgets)
    print(f'submitted {notebook} as run {run_id} (environment version {ENV_VERSION})', flush=True)
    if '--no-wait' not in sys.argv:
        sys.exit(0 if wait_and_report(run_id) else 1)
