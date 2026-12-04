import torch
from torch import nn

from models.lstm import Seq2seqLSTM


class BahdanauLSTM(Seq2seqLSTM):
    def __init__(self, d_model, n_encoder, n_decoder, dropout, vocab):
        super().__init__(d_model, n_encoder, n_decoder, dropout, vocab)
        self.decoder = nn.LSTM(2 * d_model, d_model, n_decoder, batch_first=True, dropout=dropout)
        self.W = nn.Linear(d_model, d_model)
        self.U = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, 1)

    def aligning(self, query, enc_outputs, mask):
        score = self.v(torch.tanh(self.W(query) + self.U(enc_outputs)))
        score = score.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        weights = torch.softmax(score, dim=1)
        return (weights * enc_outputs).sum(dim=1, keepdim=True)

    def forward_step(self, input_ids, state, enc_outputs, mask):
        query = state[0][-1].unsqueeze(1)
        context = self.aligning(query, enc_outputs, mask)
        decoder_input = torch.cat([self.tgt_embedding(input_ids), context], dim=-1)
        output, state = self.decoder(decoder_input, state)
        return self.output_head(output[:, 0]), state
