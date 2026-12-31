"""从本地训练好的权重估计均聚物平衡密度。"""
import argparse

import torch

from models.density import DensityModel
from models.tokenizer import SmilesTokenizer


@torch.no_grad()
def predict(checkpoint, smiles):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tokenizer = SmilesTokenizer(data["vocab"])
    ids = tokenizer.encode(smiles)
    if tokenizer.token_to_id["[UNK]"] in ids:
        raise ValueError("含训练词表以外的 token，请检查 SMILES")
    model = DensityModel(**data["config"])
    model.load_state_dict(data["weights"])
    model.eval()
    value = model(torch.tensor([ids])).item()
    return value * data["std"] + data["mean"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("smiles")
    args = parser.parse_args()
    print(f"预测平衡密度 {predict(args.checkpoint, args.smiles):.5f} g/cm³")
