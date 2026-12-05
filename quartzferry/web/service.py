"""Orchestrate the artifact lineage across public operations."""
from quartzferry.berth import release, serve
from quartzferry.berth.revisions import Revisions
from quartzferry.corpus import catalog
from quartzferry.graph import model
from quartzferry.precision import fit, plan
from quartzferry.storage.database import Database
from quartzferry.storage.objects import Objects
from quartzferry.study import intervene, policy, probe, report


class Service:
    def __init__(self, path):
        database = Database(path)
        self.objects = Objects(database)
        self.revisions = Revisions(database)

    def graph(self, body):
        return self.objects.put('graph', model.normalize(body))

    def corpus(self, body):
        return self.objects.put('corpus', catalog.normalize(body))

    def fit(self, body):
        graph_id, corpus_id = body.get('graph'), body.get('corpus')
        graph = self.objects.get('graph', graph_id)
        corpus = self.objects.get('corpus', corpus_id)
        percentile = body.get('percentile', 100)
        return self.objects.put('fit', {'graph': graph_id, 'corpus': corpus_id, 'percentile': percentile,
                                        'ranges': fit.fit(graph, corpus, percentile)})

    def plan(self, body):
        graph_id, fit_id = body.get('graph'), body.get('fit')
        graph = self.objects.get('graph', graph_id)
        ranges = self.objects.get('fit', fit_id)
        return self.objects.put('plan', plan.compile_plan(graph, graph_id, ranges, fit_id))

    def study(self, body):
        plan_id, holdout_id = body.get('plan'), body.get('holdout')
        return self.objects.put('study', self.witness(plan_id, holdout_id))

    def intervene(self, body):
        study_id = body.get('study')
        study = self.objects.get('study', study_id)
        compiled = self.objects.get('plan', study['plan'])
        graph = self.objects.get('graph', compiled['graph'])
        holdout = self.objects.get('corpus', study['holdout'])
        witness = intervene.report(graph, compiled, holdout, body.get('row'), body.get('cuts'))
        return {**witness, 'study': study_id, 'plan': study['plan'], 'holdout': study['holdout']}

    def witness(self, plan_id, holdout_id):
        compiled = self.objects.get('plan', plan_id)
        graph = self.objects.get('graph', compiled['graph'])
        ranges = self.objects.get('fit', compiled['fit'])
        fit_corpus = self.objects.get('corpus', ranges['corpus'])
        holdout = self.objects.get('corpus', holdout_id)
        return report.build(graph, compiled, fit_corpus, holdout, plan_id, holdout_id)

    def probe(self, study_id, row_id):
        study = self.objects.get('study', study_id)
        compiled = self.objects.get('plan', study['plan'])
        graph = self.objects.get('graph', compiled['graph'])
        holdout = self.objects.get('corpus', study['holdout'])
        return probe.probe(graph, compiled, holdout, row_id)

    def qualify(self, body):
        study_id = body.get('study')
        study = self.objects.get('study', study_id)
        return self.objects.put('qualification', policy.evaluate(study, study_id, body))

    def activate(self, body):
        return release.activate(self.objects, self.revisions, body)

    def restore(self, body):
        return release.restore(self.revisions, body)

    def score(self, body):
        return serve.score(self.objects, self.revisions, body)
