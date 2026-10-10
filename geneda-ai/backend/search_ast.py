import ast
import os

directory = r"c:\Users\menen\Desktop\Aventra Shield\geneda-ai\backend\text_to_synthetic"
for root, dirs, files in os.walk(directory):
    for f in files:
        if f.endswith('.py'):
            path = os.path.join(root, f)
            with open(path, 'r', encoding='utf-8') as file:
                content = file.read()
            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Compare):
                        for op in node.ops:
                            if isinstance(op, (ast.Lt, ast.Gt, ast.LtE, ast.GtE)):
                                print(f"{path}:{node.lineno}")
            except Exception as e:
                print(f"Failed to parse {path}: {e}")
