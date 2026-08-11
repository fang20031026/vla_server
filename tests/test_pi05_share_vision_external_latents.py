import ast
from pathlib import Path


def test_external_latents_keep_all_body_images():
    source = (
        Path(__file__).parents[1]
        / "src/models/vla/pi05_share_vision/modeling_pi05_share_vision.py"
    ).read_text()
    tree = ast.parse(source)

    predict_actions = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "predict_actions"
    )
    external_latents_branch = next(
        node
        for node in ast.walk(predict_actions)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "qfae_latents is not None"
    )

    assignments = {
        target.id: node.value
        for node in external_latents_branch.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }

    assert ast.unparse(assignments["latents"]) == "qfae_latents"
    assert ast.unparse(assignments["body_images"]) == "images"
    assert ast.unparse(assignments["body_masks"]) == "image_masks"
