import pytest
from src.scientific_ranking_training import build_pairwise_examples


def row(q, p, label, kind):
    return dict(paper_id='paper', question_id=q, question=q, paragraph_id=p,
                text=p, label=label, kind=kind)


def test_pairs_deterministic_and_scoped():
    rows = [row(q, q+'p', 1, 'positive') for q in ('a','b')]
    rows += [row(q, q+str(i), 0, 'hard_negative') for q in ('a','b') for i in range(4)]
    rows += [row(q, q+'r', 0, 'random_negative') for q in ('a','b')]
    pairs = build_pairwise_examples(rows)
    assert pairs == build_pairwise_examples(list(reversed(rows)))
    assert len(pairs) == 6
    for p in pairs:
        assert p['positive'] == p['question']+'p'
        assert p['negative'].startswith(p['question'])
        assert p['positive'] != p['negative']


def test_conflicting_labels_rejected():
    with pytest.raises(ValueError, match='Positive paragraph'):
        build_pairwise_examples([row('a','p',1,'positive'),row('a','p',0,'hard_negative')])


def test_no_pairs_rejected():
    with pytest.raises(ValueError, match='No valid'):
        build_pairwise_examples([row('a','p',1,'positive')])


def test_pairwise_cpu_update():
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace
    from scripts.train_scientific_reranker import train_pairwise_epoch
    class Inputs(dict):
        def to(self, device):
            return self
    def tokenizer(q, text, **kwargs):
        assert text == ['positive','negative']
        return Inputs(x=torch.tensor([[1.],[-1.]]))
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1,1,bias=False)
            torch.nn.init.zeros_(self.linear.weight)
        def forward(self,x):
            return SimpleNamespace(logits=self.linear(x))
    model = Model()
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
    batch = dict(question=['q'], positive=['positive'], negative=['negative'])
    loss = train_pairwise_epoch(model,tokenizer,[batch],opt,sched,torch.amp.GradScaler('cuda',enabled=False),'cpu',512,False)
    assert loss == pytest.approx(0.693147, rel=1e-5)
    assert model.linear.weight.item() > 0
