import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Seq2seqLSTM(nn.Module):
    def __init__(self, d_model, n_encoder, n_decoder, dropout, vocab):
        super().__init__()
        self.vocab = vocab

        self.src_embedding = nn.Embedding(vocab.total_src_tokens, d_model, padding_idx=vocab.pad_idx)
        self.tgt_embedding = nn.Embedding(vocab.total_tgt_tokens, d_model, padding_idx=vocab.pad_idx)
        self.encoder = nn.LSTM(d_model, d_model, n_encoder, batch_first=True, dropout=dropout)
        self.decoder = nn.LSTM(d_model, d_model, n_decoder, batch_first=True, dropout=dropout)
        self.output_head = nn.Linear(d_model, vocab.total_tgt_tokens)
        self.loss = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encode(self, x):
        mask = x != self.vocab.pad_idx
        packed = pack_padded_sequence(self.src_embedding(x), mask.sum(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        outputs, state = self.encoder(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True)
        return outputs, state, mask

    def forward_step(self, input_ids, state, enc_outputs, mask):
        output, state = self.decoder(self.tgt_embedding(input_ids), state)
        return self.output_head(output[:, 0]), state

    def forward(self, x, y):
        enc_outputs, state, mask = self.encode(x)
        logits = []
        # teacher forcing
        for i in range(y.shape[1] - 1):
            logit, state = self.forward_step(y[:, i:i+1], state, enc_outputs, mask)
            logits.append(logit)

        logits = torch.stack(logits, dim=1)
        return self.loss(logits.flatten(0, 1), y[:, 1:].flatten())

    def predict(self, x, max_len=100):
        enc_outputs, state, mask = self.encode(x)
        y = torch.full((x.shape[0], 1), self.vocab.bos_idx, device=x.device)
        finished = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
        outputs = []
        for _ in range(max_len):
            logit, state = self.forward_step(y, state, enc_outputs, mask)
            y = logit.argmax(dim=-1, keepdim=True)
            outputs.append(y)
            finished |= y[:, 0] == self.vocab.eos_idx
            if finished.all():
                break

        return torch.cat(outputs, dim=1)
