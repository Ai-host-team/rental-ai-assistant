import os
from pathlib import Path

import pandas as pd
import pytest

from src.ml.datasets import (
    ALLOWED,
    EXPECTED_COLUMNS,
    ROOT,
    groups_for,
    load_splits,
    read_csv,
    row_to_request,
    validate_frame,
    validate_splits,
)


def frame(rid='a', esc='0'):
    return pd.DataFrame([[rid,'  Не работает интернет!  ','wifi_problem','maintenance','apartment','A1','during','Первый запрос','Инструкция доступна','0',esc,'medium','guide','ru']],columns=EXPECTED_COLUMNS)
# Correct column order is intentional; test fixture uses a row, not actual data.


@pytest.fixture
def splits_manifest():
    splits = {'train':pd.concat([frame('a'),frame('b','1')],ignore_index=True),'validation':frame('c'),'test':frame('d','1')}
    m = pd.DataFrame([('a','escalation','train','g1'),('b','escalation','train','g1'),('c','escalation','validation','g2'),('d','escalation','test','g3')],columns=['request_id','task','split','group_id'])
    return splits,m


def test_valid(splits_manifest):
    validate_splits(*splits_manifest,'escalation')


@pytest.mark.parametrize('column,value',[('instruction',' '),('priority','bad'),('intent','search_hotel'),('needs_escalation','2'),('language','en'),('previous_dialogue',None)])
def test_invalid_frame(column,value):
    d=frame();d.loc[0,column]=value
    with pytest.raises(ValueError): validate_frame(d,'escalation')


def test_schema_and_duplicate():
    d=frame()
    with pytest.raises(ValueError): validate_frame(d.drop(columns='instruction'),'escalation')
    with pytest.raises(ValueError): validate_frame(pd.concat([d,d]),'escalation')


def test_group_leakage(splits_manifest):
    s,m=splits_manifest;m.loc[m.request_id=='d','group_id']='g1'
    with pytest.raises(ValueError,match='Group leakage'): validate_splits(s,m,'escalation')


def test_wrong_split(splits_manifest):
    s,m=splits_manifest;s['test']=frame('a')
    with pytest.raises(ValueError,match='wrong split'): validate_splits(s,m,'escalation')


def test_original_context():
    d=frame();d.loc[0,['previous_dialogue','policy_context','guest_stage','has_typos','priority']]=''
    validate_frame(d,'escalation',original=True)
    with pytest.raises(ValueError): validate_frame(d,'priority',original=True)
    with pytest.raises(ValueError): validate_frame(d,'escalation')
    req=row_to_request(d.iloc[0]); assert req.previous_dialogue=='' and req.guest_stage is None
    assert req.instruction == d.instruction.iloc[0]


@pytest.mark.parametrize('task,view,expected',[('intent','complete',(11351,2451,2749)),('escalation','complete',(1952,31,31)),('priority','complete',(1938,31,31)),('escalation','original',(1952,31,31)),('priority','original',(1938,31,31))])
def test_actual_refined(task,view,expected):
    root=Path(os.environ.get('REFINED_ROOT',ROOT))
    if not (root/'data/processed/intent_train.csv').exists():
        pytest.skip('Refined files not present; set REFINED_ROOT')
    s=load_splits(task,root,view=view)
    assert tuple(map(len,s.values()))==expected
    assert len(groups_for(s['train'],task,root))==expected[0]
    assert set(s['train']['intent']) <= ALLOWED['intent']
    if view=='complete': assert not s['train'].isna().any().any()
    else: assert s['train'].previous_dialogue.eq('').any()


@pytest.mark.parametrize('task', ['escalation','priority'])
def test_full_refined(task):
    root=Path(os.environ.get('REFINED_ROOT',ROOT))
    if not (root/'data/processed/intent_train.csv').exists():
        pytest.skip('Refined files not present; set REFINED_ROOT')
    s=load_splits(task,root,variant='full')
    assert tuple(map(len,s.values()))==(11794,31,31)


@pytest.mark.parametrize('task,prefix',[('escalation','escalation'),('priority','triage')])
def test_original_matches_archive(task,prefix):
    root=Path(os.environ.get('REFINED_ROOT',ROOT))
    if not (root/'data/processed/intent_train.csv').exists():
        pytest.skip('Refined files not present; set REFINED_ROOT')
    s=load_splits(task,root,view='original')
    for split,df in s.items():
        old=read_csv(root/f'qa/original_{prefix}_{split}.csv')
        cols=['request_id','instruction','previous_dialogue','policy_context']
        assert df.iloc[:len(old)][cols].reset_index(drop=True).equals(old[cols])
