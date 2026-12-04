import torch
from torch import nn

from models.lstm import Seq2seqLSTM


class LuongLSTM(Seq2seqLSTM):
    def __init__(self, d_model, n_encoder, n_decoder, dropout, vocab):
        super().__init__(d_model, n_encoder, n_decoder, dropout, vocab)
        self.Wa = nn.Linear(d_model, d_model, bias=False)
        self.Wc = nn.Linear(2 * d_model, d_model)

    def aligning(self, query, enc_outputs, mask):
        score = torch.bmm(query, self.Wa(enc_outputs).transpose(1, 2))
        score = score.masked_fill(~mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(score, dim=-1)
        return torch.bmm(weights, enc_outputs)

    def forward_step(self, input_ids, state, enc_outputs, mask):
        output, state = self.decoder(self.tgt_embedding(input_ids), state)
        context = self.aligning(output, enc_outputs, mask)
        output = torch.tanh(self.Wc(torch.cat([context, output], dim=-1)))
        return self.output_head(output[:, 0]), state
