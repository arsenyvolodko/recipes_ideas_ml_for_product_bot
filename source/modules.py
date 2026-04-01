"""
Pytorch Lightning Modules.
"""

import numpy as np
import pytorch_lightning as pl
import torch
from torch import nn


class SeqRecBase(pl.LightningModule):

    def __init__(self, model, lr=1e-3, padding_idx=0,
                 predict_top_k=10, filter_seen=True):

        super().__init__()

        self.model = model
        self.lr = lr
        self.padding_idx = padding_idx
        self.predict_top_k = predict_top_k
        self.filter_seen = filter_seen

    def configure_optimizers(self):

        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

    def predict_step(self, batch, batch_idx):

        preds, scores = self.make_prediction(batch)

        scores = scores.detach().cpu().numpy()
        preds = preds.detach().cpu().numpy()
        user_ids = batch['user_id'].detach().cpu().numpy()

        return {'preds': preds, 'scores': scores, 'user_ids': user_ids}

    def validation_step(self, batch, batch_idx):

        outputs = self.prediction_output(batch)

        last_item_idx = (batch['input_ids'] != self.padding_idx).sum(axis=1) - 1
        outputs_for_val = outputs[torch.arange(outputs.size(0)), last_item_idx, :]
        val_loss = self.compute_loss(outputs_for_val, batch)

        preds, _ = self.transform_prediction(batch, outputs)
        metrics = self.compute_val_metrics(batch['target'], preds)
        
        self.log_dict({"val_ndcg": metrics['ndcg'],
                       "val_hit_rate": metrics['hit_rate'],
                       "val_mrr": metrics['mrr'],
                       "val_loss": val_loss},
                         on_step=False, 
                         on_epoch=True, 
                         prog_bar=True, 
                         logger=True)
    
    def make_prediction(self, batch):

        outputs = self.prediction_output(batch)
        return self.transform_prediction(batch, outputs)


    def transform_prediction(self, batch, outputs):
        input_ids = batch['input_ids']
        rows_ids = torch.arange(input_ids.shape[0], dtype=torch.long, device=input_ids.device)
        last_item_idx = (input_ids != self.padding_idx).sum(axis=1) - 1
        preds = outputs[rows_ids, last_item_idx, :]

        scores, preds = torch.sort(preds, descending=True)

        if self.filter_seen:
            seen_items = batch['full_history']
            preds, scores = self.filter_seen_items(preds, scores, seen_items)
        else:
            scores = scores[:, :self.predict_top_k]
            preds = preds[:, :self.predict_top_k]

        return preds, scores

    def filter_seen_items(self, preds, scores, seen_items):

        max_len = seen_items.size(1)
        scores = scores[:, :self.predict_top_k + max_len]
        preds = preds[:, :self.predict_top_k + max_len]

        final_preds, final_scores = [], []
        for i in range(preds.size(0)):
            not_seen_indexes = torch.isin(preds[i], seen_items[i], invert=True)
            pred = preds[i, not_seen_indexes][:self.predict_top_k]
            score = scores[i, not_seen_indexes][:self.predict_top_k]
            final_preds.append(pred)
            final_scores.append(score)

        final_preds = torch.vstack(final_preds)
        final_scores = torch.vstack(final_scores)

        return final_preds, final_scores

    def compute_val_metrics(self, targets, preds):

        ndcg, hit_rate, mrr = 0, 0, 0

        for i, pred in enumerate(preds):
            if torch.isin(targets[i], pred).item():
                hit_rate += 1
                rank = torch.where(pred == targets[i])[0].item() + 1
                ndcg += 1 / np.log2(rank + 1)
                mrr += 1 / rank

        hit_rate = hit_rate / len(targets)
        ndcg = ndcg / len(targets)
        mrr = mrr / len(targets)

        return {'ndcg': ndcg, 'hit_rate': hit_rate, 'mrr': mrr}


class SeqRec(SeqRecBase):

    def training_step(self, batch, batch_idx):
    
        if 'num_feat_seqs' in batch:
            outputs = self.model(batch['input_ids'], batch['attention_mask'], batch['num_feat_seqs'])
        else:
            outputs = self.model(batch['input_ids'], batch['attention_mask'])
        loss = self.compute_loss(outputs, batch)
        
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def compute_loss(self, outputs, batch):

        loss_fct = nn.CrossEntropyLoss()
        labels_key = 'labels' if 'labels' in batch else 'target'
        loss = loss_fct(outputs.view(-1, outputs.size(-1)), batch[labels_key].view(-1))
        
        return loss

    def prediction_output(self, batch):
        
        if 'num_feat_seqs' in batch:
            return self.model(batch['input_ids'], batch['attention_mask'], batch['num_feat_seqs'])
        else:
            return self.model(batch['input_ids'], batch['attention_mask'])
        
        
