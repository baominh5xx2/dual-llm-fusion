import json

filepath = r'f:\NLP\Task4\ViHLM_NLI\draw\main.ipynb'
with open(filepath, 'r', encoding='utf-8') as f:
    d = json.load(f)

for cell in d['cells']:
    if cell['cell_type'] == 'code':
        # Let's fix the source
        new_source = []
        for line in cell['source']:
            # For the first pandas code block
            if "'background-color': '#ffffff'\\n" == line or "'background-color': '#ffffff'\n" == line:
                new_source.append("'background-color': '#ffffff',\n")
                new_source.append("    'color': '#1a1a1a'\n")
            else:
                new_source.append(line)
        cell['source'] = new_source
        
        # Clear the output so that when Jupyter reloads it doesn't show old white text on white bg
        cell['outputs'] = []
        cell['execution_count'] = None

with open(filepath, 'w', encoding='utf-8') as f:
    json.dump(d, f, indent=1, ensure_ascii=False)
