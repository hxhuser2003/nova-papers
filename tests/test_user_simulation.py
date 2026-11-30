from scripts.simulate_user_questions import describe, summarize

def test_browser_status_is_not_raw_sse():
    row={'answer':'Unanswerable','error':'','statuses':['Reading "Exact title"…','Searching: query','Reformatting response…','Drafting answer…'],'completed':True,'latency_upper_s':12}
    got=describe(row,{'Exact title':['123']})
    assert got['selected_paper_id']=='123'
    assert got['read_count']==0 and got['search_count']==1
    assert got['actions']==['search','judge_or_format_error','answer']
    assert got['rounds_observed']==3 and got['judge_count'] is None
    assert got['unanswerable']

def test_wrong_paper_not_blame_agent():
    row={'answer':'Unanswerable','error':'','statuses':['Reading "Wrong"…','Searching: q','Drafting answer…'],'completed':True,'latency_upper_s':1,'paper_id_hint':'1','expected':{'answers':[{'answer_type':'yes_no','answer_text':'Yes'}]}}
    row.update(describe(row,{'Wrong':['2']}))
    assert row['paper_match'] is False and row['wrong_unanswerable'] is True
    s=summarize([dict(row,category='test')])
    assert s['read_split_correct_paper']['no_read']['n']==0

def test_compound_does_not_score_as_alternative_answers():
    row={'answer':'Yes','error':'','statuses':[],'completed':True,'expected':{'components':[{'answers':[{'answer_type':'yes_no','answer_text':'Yes'}]},{'answers':[{'answer_type':'yes_no','answer_text':'No'}]}]}}
    got=describe(row,{})
    assert got['answer_f1']==0.5

def test_failures_remain_in_primary_read_split():
    row={'answer':'','error':'forced_answer_invalid','statuses':['Reading "T"…','Reading paragraph p_1'],'completed':True,'expected':{'answers':[{'answer_type':'yes_no','answer_text':'Yes'}]},'paper_id_hint':'1','category':'full_read'}
    row.update(describe(row,{'T':['1']}))
    assert summarize([row])['read_split_all_gold']['read']['n']==1

def test_read_argument_shape_is_not_read_success():
    row={'answer':'Sufficient','error':'','statuses':['Reading "T"…','Reading paragraph [p_39]'],'completed':True,'expected':{'answers':[{'answer_type':'yes_no','answer_text':'Yes'}]}}
    got=describe(row,{'T':['1']})
    assert got['read_arguments']==['[p_39]']
    assert got['invalid_read_argument_count']==1
    assert got['yes_no_format_ok'] is False

def test_partial_answer_on_failed_stream_scores_zero():
    row={'answer':'Yes','error':'stream ended early','statuses':['Drafting answer…'],'completed':False,'expected':{'answers':[{'answer_type':'yes_no','answer_text':'Yes'}]}}
    got=describe(row,{})
    assert got['answered'] is False
    assert got['answer_f1']==0.0
