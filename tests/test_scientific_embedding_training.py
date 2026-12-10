import pytest
import torch
from src.scientific_embedding_training import build_triplets, evaluate_retrieval, cosine_triplet_loss
from scripts.train_scientific_embedder import train_epoch, prepare_features


def row(kind, text, pid, label):
    return dict(paper_id='p', question_id='q', question='why', paragraph_id=pid, text=text, kind=kind, label=label)


def test_triplets_exclude_duplicate_positive_text():
    rows = [row('positive','gold evidence','a',1), row('hard_negative','gold   evidence','b',0),
            row('hard_negative','related','c',0), row('random_negative','other','d',0)]
    result = build_triplets(rows)
    assert {r['negative'] for r in result} == {'related','other'}
    assert result == build_triplets(rows)


def test_loss_prefers_positive_and_has_gradients():
    q = torch.tensor([[1.,0.]], requires_grad=True)
    p = torch.tensor([[0.,1.]], requires_grad=True)
    n = torch.tensor([[1.,1.]], requires_grad=True)
    loss = cosine_triplet_loss(q,p,n)
    assert loss > 0
    loss.backward()
    assert torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
    assert cosine_triplet_loss(q.detach(),q.detach(),-q.detach()) == 0


def collection():
    chunks = [dict(paper_id='p', chunk_id=str(i), paragraph_id=str(i), text=f'chunk {i}',
                   original_paragraph=f'paragraph {i}') for i in range(22)]
    question = dict(question_id='q', question='why', evidence=[['paragraph 21']], candidates=chunks[:20])
    return [('p',chunks,[question])]


def test_full_pool_can_recover_previously_missing_evidence():
    def rank(q,c):
        assert q == ['why'] and len(c) == 22 and 'original_paragraph' not in c[0]
        return [[dict(x,search_score=1.) for x in reversed(c)]]
    scores, rows, parity = evaluate_retrieval(collection(),rank)
    assert scores['at_1']['evidence_f1'] == 1
    assert scores['at_20']['text_evidence_recall'] == 1
    assert parity['same_top20_set'] == 0
    assert rows[0]['candidate_ids'][0] == '21'


def test_frozen_pool_rejected():
    with pytest.raises(ValueError, match='every paper chunk'):
        evaluate_retrieval(collection(), lambda q,c: [[dict(x,search_score=1.) for x in c[:20]]])


def test_scope_rejected():
    with pytest.raises(ValueError, match='Invalid retrieval result'):
        evaluate_retrieval(collection(), lambda q,c: [[dict(x,paper_id='other',search_score=1.) for x in c]])


def test_optimizer_step_on_cpu():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(3,4)
        def tokenize(self,texts):
            return {'ids':torch.tensor([{'q':0,'p':1,'n':2}[x] for x in texts])}
        def forward(self,features):
            return {'sentence_embedding':self.embed(features['ids'])}
    model=Tiny()
    with torch.no_grad():
        model.embed.weight.copy_(torch.tensor([[1.,0.,0.,0.],[0.,1.,0.,0.],[1.,1.,0.,0.]]))
    before=model.embed.weight.detach().clone()
    opt=torch.optim.AdamW(model.parameters(),lr=.01)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    loader=torch.utils.data.DataLoader([dict(question='q',positive='p',negative='n')],batch_size=1)
    loss=train_epoch(model,loader,opt,scheduler,torch.amp.GradScaler('cuda',enabled=False),'cpu',False,.2)
    assert loss>0 and not torch.equal(before,model.embed.weight)


def test_validation_reconstructs_source_and_rejects_changed_gold(monkeypatch):
    import src.scientific_embedding_training as mod
    source = dict(id='p',title='Paper',abstract='Abstract text',
                  full_text=[dict(section_name='Methods',paragraphs=['Gold text','Other text'])],
                  qas=[dict(question_id='q',question='why',answers=[dict(answer=dict(evidence=['Gold text']))])])
    monkeypatch.setattr(mod,'validate_pinned_pilot',lambda rows: None)
    split = dict(train=['t'],validation=['p'],pilot=['old'])
    monkeypatch.setattr(mod,'split_papers',lambda rows,seed: split)
    manifest = dict(seed=42,splits=split,selected=dict(validation=['p']))
    chunks=mod.build_corpus([source],limit=1)['chunks']
    raw=mod.raw_paragraphs(source)
    candidate=dict(chunks[0],original_paragraph=raw[0,1])
    val=[dict(paper_id='p',question_id='q',question='why',evidence=[['Gold text']],candidates=[candidate])]
    papers=mod.validation_papers([source],manifest,val)
    assert len(papers[0][1])==3
    val[0]['evidence']=[['Changed']]
    with pytest.raises(ValueError, match='gold reference'):
        mod.validation_papers([source],manifest,val)


def test_preprocess_keeps_metadata_and_moves_only_tensors():
    class ModernModel:
        def preprocess(self, texts):
            assert texts == ['question', 'positive', 'negative']
            return {'input_ids': torch.tensor([1, 2, 3]),
                    'text_key': 'text', 'prompt_length': 0}
        def tokenize(self, texts):
            raise AssertionError('Deprecated tokenize should not be called')

    prepared = prepare_features(ModernModel(),
                                ['question', 'positive', 'negative'], 'cpu')
    assert prepared['input_ids'].device.type == 'cpu'
    assert prepared['text_key'] == 'text'
    assert prepared['prompt_length'] == 0
