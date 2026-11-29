"""Complete trajectory epochs, with deterministic grouping and audited visits.

An item is a reference trajectory from which the trainer selects a causal
window. This is deliberately not an every-frame or every-window epoch.
"""
import hashlib
import json
import math
import random
from collections import Counter


class EpochCourse:
    def __init__(self, rows, epochs, batch_size, seed=20261119):
        if epochs < 1 or batch_size < 1 or not rows:
            raise ValueError('Positive complete epoch, item and batch budgets required')
        ids=[row['dataset_id'] for row in rows]
        if len(set(ids))!=len(ids):raise ValueError('Epoch item IDs must be unique')
        if any(row['loader'] not in ('augmentation','legacy','rigid','joint','surface','self','mixed','rod','elastic_rod') for row in rows):
            raise ValueError('This course accepts native reference loaders only, no behavioral robot replay')
        self.rows,self.epochs,self.batch_size,self.seed=list(rows),int(epochs),int(batch_size),int(seed)
        self.batches_per_epoch=math.ceil(len(rows)/batch_size)
        self.updates=self.batches_per_epoch*self.epochs
        self.ids=set(ids)
        self.digest=hashlib.sha256(json.dumps(dict(ids=ids,epochs=epochs,batch_size=batch_size,seed=seed),sort_keys=True).encode()).hexdigest()
        self._epoch=None;self._order=None

    def group(self, update):
        if not 1<=update<=self.updates:raise ValueError('Optimizer update is outside the complete epoch course')
        epoch,batch=divmod(update-1,self.batches_per_epoch)
        if self._epoch!=epoch:
            order=list(self.rows);random.Random(self.seed+epoch).shuffle(order)
            self._epoch,self._order=epoch,order
        offset=batch*self.batch_size
        return self._order[offset:offset+self.batch_size],epoch+1,batch+1

    def audit(self, epoch, updates):
        if len(updates)!=self.batches_per_epoch:raise ValueError('An incomplete optimizer prefix cannot count as an epoch')
        counts=Counter(row['dataset'] for update in updates for row in update['microbatches'])
        if set(counts)!=self.ids or any(value!=1 for value in counts.values()):
            raise ValueError('Complete epoch coverage failed: missing, duplicate or foreign training trajectories')
        return dict(epoch=epoch,status='PASS',unique_trajectories=len(counts),
                    visits=sum(counts.values()),optimizer_updates=len(updates),
                    mean_training_loss=sum(u['loss'] for u in updates)/len(updates),
                    first_update=updates[0]['update'],last_update=updates[-1]['update'])


def cosine_scale(update,total,warmup=0,minimum=.05):
    if not 1<=update<=total or not 0<=warmup<total or not 0<minimum<=1:
        raise ValueError('Invalid bounded cosine learning-rate course')
    if update<=warmup:return update/max(warmup,1)
    progress=(update-warmup)/max(total-warmup,1)
    return minimum+(1-minimum)*.5*(1+math.cos(math.pi*progress))
