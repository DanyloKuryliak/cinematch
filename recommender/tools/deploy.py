"""Import recommender notebooks/files into the Databricks workspace.

Notebooks are imported as .ipynb with serverless environment version 6 in their metadata
(a SOURCE import would reset it; older versions block pyspark.ml ALS).

Usage (from the repository root, with the 'ucu' CLI profile logged in):
    python recommender/tools/deploy.py 01_split 03_als        # notebooks: recommender/<name>.py
    python recommender/tools/deploy.py recommender.py          # plain Python file (not a notebook)
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

PROFILE = 'ucu'
ENV_VERSION = '6'
WORKSPACE_DIR = '/Shared/CineMatch/recommender'
LOCAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
WINGET_CLI = os.path.expandvars(r'%LOCALAPPDATA%\Microsoft\WinGet\Packages'
                                r'\Databricks.DatabricksCLI_Microsoft.Winget.Source_8wekyb3d8bbwe\databricks.exe')
CLI = shutil.which('databricks') or WINGET_CLI


def databricks(*args):
    result = subprocess.run([CLI, *args, '-p', PROFILE], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f'databricks {" ".join(args)} failed:\n{result.stderr or result.stdout}')
    return result.stdout


def source_to_ipynb(source_text, name):
    body = source_text.split('\n', 1)[1] if source_text.startswith('# Databricks notebook source') else source_text
    cells = []
    for chunk in body.split('# COMMAND ----------'):
        lines = chunk.strip('\n').split('\n')
        if all(line.startswith('# MAGIC') for line in lines if line.strip()):
            lines = [line[len('# MAGIC '):] if line.startswith('# MAGIC ') else line[len('# MAGIC'):]
                     for line in lines]
        text = '\n'.join(lines).strip('\n')
        if text:
            cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                          'source': text.splitlines(keepends=True)})
    return {'cells': cells, 'nbformat': 4, 'nbformat_minor': 0,
            'metadata': {'language_info': {'name': 'python'},
                         'application/vnd.databricks.v1+notebook': {
                             'notebookName': name, 'language': 'python',
                             'environmentMetadata': {'base_environment': '',
                                                     'environment_version': ENV_VERSION}}}}


def deploy_notebook(name):
    with open(os.path.join(LOCAL_DIR, f'{name}.py'), encoding='utf-8') as f:
        notebook = source_to_ipynb(f.read(), name)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f'{name}.ipynb')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(notebook, f)
        databricks('workspace', 'import', f'{WORKSPACE_DIR}/{name}', '--file', path,
                   '--format', 'JUPYTER', '--overwrite')
        back = os.path.join(tmp, 'back.ipynb')
        databricks('workspace', 'export', f'{WORKSPACE_DIR}/{name}', '--format', 'JUPYTER', '--file', back)
        with open(back, encoding='utf-8') as f:
            meta = json.load(f)['metadata']['application/vnd.databricks.v1+notebook']
    version = (meta.get('environmentMetadata') or {}).get('environment_version')
    status = 'OK' if version == ENV_VERSION else 'WRONG - set it in the UI'
    print(f'{name}: imported, {len(notebook["cells"])} cells, environment_version={version} ({status})')


def deploy_file(file_name):
    databricks('workspace', 'import', f'{WORKSPACE_DIR}/{file_name}',
               '--file', os.path.join(LOCAL_DIR, file_name), '--format', 'AUTO', '--overwrite')
    print(f'{file_name}: imported as a workspace file')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for item in sys.argv[1:]:
        deploy_file(item) if item.endswith('.py') else deploy_notebook(item)
