"""Дообучение последнего трансформерного блока на тройках запрос/эталон/контрпример."""
import argparse
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from app.core.config import settings
from app.services.encoder_weights import WEIGHTS
from app.services.kb_memory import load_direct_qa, normalize_question

HERE = Path(__file__).resolve().parent


def embed(texts, tokenizer, model):
    tokens = tokenizer(texts, return_tensors='pt', padding=True, truncation=True, max_length=256)
    hidden = model(**tokens).last_hidden_state
    mask = tokens['attention_mask'].unsqueeze(-1)
    return F.normalize((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1), dim=1)


@torch.no_grad()
def evaluate(rows, tokenizer, model):
    model.eval()
    def vectors(texts):
        return torch.cat([embed(texts[i:i+16], tokenizer, model) for i in range(0,len(texts),16)])
    cards = list(load_direct_qa())
    questions = [c.question for c in cards]
    by_question = {c.question:normalize_question(c.answer) for c in cards}
    xs = vectors([r['query'] for r in rows])
    scores = xs @ vectors(questions).T
    top = scores.argsort(descending=True)[:, :3].tolist()
    ranks = [next((j for j,idx in enumerate(group,1) if by_question[questions[idx]] ==
                   by_question[r['positive_question']]),0) for group,r in zip(top,rows)]
    return {'queries':len(rows), 'top1_equivalent_answer':ranks.count(1),
            'top3_equivalent_answer':sum(bool(rank) for rank in ranks)}


def train(epochs, seed, threads, target):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    revision = settings.embedding_revision
    tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model,revision=revision)
    model = AutoModel.from_pretrained(settings.embedding_model,revision=revision,use_safetensors=True)
    path = HERE/'dataset.jsonl'
    rows = [json.loads(line) for line in path.read_text('utf8').splitlines() if line.strip()]
    train_rows = [r for r in rows if r['split']=='train']
    holdout = [r for r in rows if r['split']=='holdout']
    if not train_rows or not holdout:
        raise ValueError('Пустая обучающая или контрольная часть')
    before = evaluate(holdout,tokenizer,model)
    for param in model.parameters():
        param.requires_grad_(False)
    block = model.encoder.layer[-1]
    block.requires_grad_(True)
    optimizer = torch.optim.AdamW(block.parameters(),lr=3e-5,weight_decay=0.01)
    losses = []
    for epoch in range(epochs):
        model.eval()  # Замороженная часть и dropout воспроизводимы. Градиент активен у блока.
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        total = 0.
        for start in range(0,len(order),12):
            batch = [train_rows[i] for i in order[start:start+12]]
            queries = [r['query'] for r in batch]
            pos, neg = [], []
            for r in batch:
                # Учим оба типа представления, используемые в приложении.
                with_answer = rng.random() < 0.5
                for prefix, values in [('positive',pos),('negative',neg)]:
                    text = r[prefix+'_question']
                    if with_answer:
                        text += '\n' + r[prefix+'_passage']
                    values.append(text)
            q,p,n = embed(queries+pos+neg,tokenizer,model).chunk(3)
            positive, negative = (q*p).sum(-1), (q*n).sum(-1)
            loss = (F.relu(.18-positive+negative) + .4*F.relu(.87-positive)).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(block.parameters(),1.)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total/len(order))
        print(f'Эпоха {epoch+1}/{epochs}: loss={losses[-1]:.5f}',flush=True)
    after = evaluate(holdout,tokenizer,model)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        save_file(block.state_dict(),str(tmp),metadata={'model':settings.embedding_model,'revision':revision})
        tmp.chmod(0o644)
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)
    report=dict(model=settings.embedding_model,revision=revision, epochs=epochs,seed=seed,threads=threads,
                train_rows=len(train_rows),cards=len(load_direct_qa()),trained_parameters=sum(p.numel() for p in block.parameters()),
                train_loss=losses,before=before,after=after,dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                weights_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (target.parent/'training_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf8')
    print(before,after,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--seed',type=int,default=74)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--output',type=Path,default=WEIGHTS)
    args=parser.parse_args()
    if min(args.epochs,args.threads)<1:
        parser.error('Нужны положительные значения epochs и threads')
    train(args.epochs,args.seed,args.threads,args.output)
