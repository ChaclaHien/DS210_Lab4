import torch
from tqdm import tqdm
from rouge_score.rouge_scorer import RougeScorer


class SpaceTokenizer:
    # tokenizer mặc định của rouge_score làm mất dấu tiếng Việt
    def tokenize(self, text):
        return text.split()


scorer = RougeScorer(["rougeL"], tokenizer=SpaceTokenizer())


def train(epoch, model, dataloader, optim, device):
    model.train()
    running_loss = 0
    with tqdm(desc=f"Epoch {epoch} - Training", total=len(dataloader)) as pbar:
        for it, items in enumerate(dataloader):
            loss = model(items["english"].to(device), items["vietnamese"].to(device))

            optim.zero_grad()
            loss.backward()
            optim.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=running_loss / (it + 1))
            pbar.update()


def evaluate(model, dataloader, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for items in tqdm(dataloader, desc="Evaluating"):
            predicted_ids = model.predict(items["english"].to(device))
            refs = model.vocab.decode_sentence(items["vietnamese"], "vietnamese")
            hypos = model.vocab.decode_sentence(predicted_ids, "vietnamese")
            for ref, hypo in zip(refs, hypos):
                scores.append(scorer.score(ref, hypo)["rougeL"].fmeasure)

    return sum(scores) / len(scores)
