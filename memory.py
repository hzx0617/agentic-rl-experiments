"""Action selection with one per-episode memory. No calls to a simulator."""
from collections import Counter

RULES=('greedy','noop','visit')

class ActionMemory:
    def __init__(self,rule):
        if rule not in RULES:raise ValueError(rule)
        self.rule=rule
        self.count=Counter()
        self.noops=set()
        self.noop=self.repeat=0

    def choose(self,state,rank):
        """rank must contain stable, unique action IDs ordered best first."""
        if not rank or len(set(rank))!=len(rank):raise ValueError('empty or duplicate actions')
        if self.rule=='visit':
            return min(rank,key=lambda a:self.count[state,a])
        if self.rule=='noop':
            return next((a for a in rank if (state,a) not in self.noops),rank[0])
        return rank[0]

    def observe(self,before,action,after):
        key=before,action
        self.repeat+=int(self.count[key]>0)
        self.count[key]+=1
        if before==after:
            self.noops.add(key)
            self.noop+=1
