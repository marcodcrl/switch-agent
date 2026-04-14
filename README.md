Steps:
1- clone repo:

```bash
git clone https://github.com/marcodcrl/switch-agent.git
cd switch-agent
git checkout artifacts_support
```
2- Update submodule:

```bash
git submodule update --init --recursive
# git submodule update --remote --recursive
```

3- launch uvicorn server:

```bash
uvicorn agent_api:app --host 127.0.0.1 --port 8001 --reload
```

4- The current behavior is to use the provided mlruns folder to load the model with runid ("98c02673ce8c44a3b68ec64732a164cb"). In case of customiaztion, you can modify the agent_api file.py file

```python agent_api.py
agent = EnhancedRAGAgent(llm, enable_ml_context=True, 
                            mlruns_path=<path_to_mlruns>, #path to mlruns folder
                            run_id=<run_id>) #run id
```

5- To run the machine learning experiments, you can use this repo: https://github.com/marcodcrl/switchquest-xai.git and checkout to branch "en_version"

