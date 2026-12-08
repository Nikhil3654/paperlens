import hashlib
import json
import pytest
from src.scientific_ranking_training import load_training_data, positive_weight, evaluate_candidates
from src.scientific_ranking_data import (PILOT_HASH, EMBEDDING_MODEL, EMBEDDING_REVISION, RERANKER_MODEL, RERANKER_REVISION)
from src.qasper_pilot import DEFAULT_REVISION


def fixture(root):
    train = [dict(paper_id='t0', question_id='tq', question='What?', text='positive', label=1, paragraph_id='p'),
             dict(paper_id='t0', question_id='tq', question='What?', text='negative', label=0, paragraph_id='n')]
    val = [dict(paper_id='v0', question_id='vq', question='What?', evidence=[['Gold']], candidates=[
        dict(paper_id='v0', chunk_id='a', paragraph_id='a', text='Negative', original_paragraph='Negative'),
        dict(paper_id='v0', chunk_id='b', paragraph_id='b', text='Gold', original_paragraph='Gold')])]
    manifest = dict(dataset='allenai/qasper', source_split='train', revision=DEFAULT_REVISION, pilot_hash=PILOT_HASH,
                    embedding_model=EMBEDDING_MODEL, embedding_revision=EMBEDDING_REVISION,
                    initial_reranker=RERANKER_MODEL, initial_reranker_revision=RERANKER_REVISION, candidate_depth=20,
                    splits={k: [f'{k[0]}{i}' for i in range(n)] for k,n in [('train',750),('validation',88),('pilot',50)]},
                    selected={'train':['t0'], 'validation':['v0']}, smoke_run=True, sha256={})
    for name, rows in [('train',train),('validation',val)]:
        path = root / f'{name}.jsonl'
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        manifest['sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root/'manifest.json').write_text(json.dumps(manifest))
    return train,val


def test_verified_data(tmp_path):
    fixture(tmp_path)
    _, train, val = load_training_data(tmp_path)
    assert len(train)==2 and len(val)==1 and positive_weight(train)==1


def test_checksum(tmp_path):
    fixture(tmp_path)
    (tmp_path/'train.jsonl').write_text('modified')
    with pytest.raises(ValueError, match='Checksum'):
        load_training_data(tmp_path)


def test_overlap(tmp_path):
    fixture(tmp_path)
    p=tmp_path/'manifest.json'; m=json.loads(p.read_text()); m['splits']['pilot'][0]='t0'; p.write_text(json.dumps(m))
    with pytest.raises(ValueError, match='disjoint'):
        load_training_data(tmp_path)


def test_rank_and_candidate_recall(tmp_path):
    _, val=fixture(tmp_path)
    before,_=evaluate_candidates(val, lambda pairs: [1,0])
    after,_=evaluate_candidates(val, lambda pairs: [0,1])
    assert before['at_1']['evidence_f1']==0 and after['at_1']['evidence_f1']==1
    assert before['at_20']==after['at_20']


def test_invalid_scores(tmp_path):
    _, val=fixture(tmp_path)
    with pytest.raises(ValueError, match='Invalid ranking'):
        evaluate_candidates(val, lambda pairs: [float('nan'), 0])


def test_real_cpu_training_step():
    torch=pytest.importorskip('torch')
    from scripts.train_scientific_reranker import train_epoch
    from types import SimpleNamespace
    class Inputs(dict):
        def to(self, device):
            return self
    def tokenizer(q, text, **kwargs):
        return Inputs(x=torch.tensor([[1.],[2.]]))
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.linear=torch.nn.Linear(1,1)
        def forward(self,x):
            return SimpleNamespace(logits=self.linear(x))
    m=Model(); opt=torch.optim.AdamW(m.parameters(),lr=.01)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    old=m.linear.weight.detach().clone()
    batch={'question':['q','q'],'text':['a','b'],'label':torch.tensor([1,0])}
    loss=train_epoch(m,tokenizer,[batch],opt,sched,torch.amp.GradScaler('cuda',enabled=False),'cpu',2.,512,False)
    assert loss>0 and not torch.equal(old,m.linear.weight)
