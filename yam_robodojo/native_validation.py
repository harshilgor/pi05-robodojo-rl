"""Isaac-only diagnostic. Controlled tests use an isolated copy of the native rule queues."""
import json, os, sys, traceback
from copy import copy, deepcopy
import run_yam as yam
from yam_tasks import YamTaskEnv
from yam_rewards import ShapedYam


def controlled(source):
    rm = copy(source)
    rm.env = copy(source.env)
    rm.env.success = deepcopy(source.env.success)
    rm.func_parser = copy(source.func_parser)
    rm.func_parser.env = rm.env
    rm.check_list = deepcopy(source.check_list)
    rm.query_list = deepcopy(source.query_list)
    checks = rm.check_list[0]
    queries = rm.query_list[0]
    sizes = [len(stage) for stage in checks]
    targets = [int(q[1]) for q in queries]
    assert sizes and all(sizes)
    # Supply truth values only at the leaf level. Keep native AND/OR and queue handling.
    def atoms(item):
        if isinstance(item,list):
            for part in item:
                yield from atoms(part)
        else:
            yield item
    def feed(items):
        ids = {id(atom) for atom in atoms(items)}
        rm.call_func_parser = lambda check,env_idx: float(id(check) in ids)
    tested = 0
    stages = []
    while checks:
        stage = checks[0]
        before = len(checks)
        for i in range(len(stage)):
            feed(stage[:i]+stage[i+1:])
            rm.step()
            assert len(checks)==before and rm.get_reward()[0]==0
            tested += 1
        pulse = []
        for q in queries:
            for atom in atoms(stage):
                if atom[0]=='is_joint_position_below_ratio' and atom[1]['label']==q[0][0][1]['label']:
                    pulse.extend(q[0])
        feed(stage+pulse)
        rm.step()
        assert len(checks)==before-1
        stages.append(float(rm.get_reward()[0]))
    assert not any(stages[:-1]) and stages[-1]==1, (stages,queries)
    for q in queries:
        if q[1]:
            q[2] -= 1
            assert rm.get_reward()[0]==0
            q[2] += 1
    if queries:
        queries[0][2] = queries[0][1]+1
        assert rm.get_reward()[0]==0
    return dict(clauses=tested,stages=sizes,targets=targets,controlled_rewards=stages)


def main():
    a = yam.args
    sim = yam.build_env()
    yam.support_weight(sim,a.weight_support)
    env = ShapedYam(YamTaskEnv(sim,yam,900))
    obs,info = env.reset(options={'layout':0})
    env.env.max_steps = 12
    hold = obs['state'].copy()
    data = dict(task=a.task_name, family=info['family'],hold=[])
    for t in range(12):
        _,reward,term,trunc,info = env.step(hold)
        data['hold'].append(float(reward))
        assert not term and not info['success'] and trunc==(t==11)
    data.update(controlled(sim.reward_manager))
    (a.out/(a.task_name+'.json')).write_text(json.dumps(data))


try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
os._exit(0)
