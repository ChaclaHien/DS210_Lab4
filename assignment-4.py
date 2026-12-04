import os
import sys
import torch
from torch.utils.data import DataLoader

from data_utils.vocab import Vocab
from data_utils.phomt_dataset import PhoMTDataset, collate_fn
from models import Seq2seqLSTM, BahdanauLSTM, LuongLSTM
from utils.engine import train, evaluate

device = "cuda" if torch.cuda.is_available() else "cpu"


def run(bai, model_class, vocab, train_loader, dev_loader, test_loader):
    print(f"===== Bài {bai}: {model_class.__name__} =====")
    model = model_class(d_model=256, n_encoder=3, n_decoder=3, dropout=0.1, vocab=vocab).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=0.001)

    os.makedirs("checkpoints", exist_ok=True)
    checkpoint = f"checkpoints/bai{bai}.pth"
    best_score, patience, epoch = -1, 0, 0

    while patience < 5:
        train(epoch, model, train_loader, optim, device)
        score = evaluate(model, dev_loader, device)
        print(f"Dev ROUGE-L: {score:.4f}")

        if score > best_score:
            best_score, patience = score, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            patience += 1
        epoch += 1

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    score = evaluate(model, test_loader, device)
    print(f"Test ROUGE-L: {score:.4f}")
    return score


def main():
    vocab = Vocab("datasets", src_language="english", tgt_language="vietnamese")

    train_loader = DataLoader(PhoMTDataset("datasets/small-train.json", vocab),
                              batch_size=32, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(PhoMTDataset("datasets/small-dev.json", vocab),
                            batch_size=1, collate_fn=collate_fn)
    test_loader = DataLoader(PhoMTDataset("datasets/small-test.json", vocab),
                             batch_size=1, collate_fn=collate_fn)

    models = {"1": Seq2seqLSTM, "2": BahdanauLSTM, "3": LuongLSTM}
    results = {}
    for bai in sys.argv[1:] or models:
        results[bai] = run(bai, models[bai], vocab, train_loader, dev_loader, test_loader)

    for bai, score in results.items():
        print(f"Bài {bai} - Test ROUGE-L: {score:.4f}")


if __name__ == "__main__":
    main()
