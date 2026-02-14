import os, joblib, json

def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path,'w') as f:
        json.dump(obj, f, indent=2)

def load_json(path):
    with open(path,'r') as f:
        import json
        return json.load(f)
