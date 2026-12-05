"""Orchestrate the artifact lineage across public operations."""
from quartzferry.berth import release, serve
from quartzferry.berth.revisions import Revisions
from quartzferry.corpus import catalog
from quartzferry.graph import model
from quartzferry.precision import fit, plan
from quartzferry.selection.engine import select_calibration
from quartzferry.storage.database import Database
from quartzferry.storage.objects import Objects
from quartzferry.study import policy, probe, report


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
        compiled = self.objects.get('plan', plan_id)
        graph = self.objects.get('graph', compiled['graph'])
        ranges = self.objects.get('fit', compiled['fit'])
        fit_corpus = self.objects.get('corpus', ranges['corpus'])
        holdout = self.objects.get('corpus', holdout_id)
        return self.objects.put('study', report.build(graph, compiled, fit_corpus, holdout, plan_id, holdout_id))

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

    def _reference_or_body(self, value, kind):
        if isinstance(value, str):
            return self.objects.get(kind, value)
        return value

    def select(self, body):
        """Calibration row selection; graph/candidates/holdout accept ids or inline bodies."""
        request = dict(body)
        request['graph'] = self._reference_or_body(body.get('graph'), 'graph')
        request['candidates'] = self._reference_or_body(body.get('candidates'), 'corpus')
        if body.get('holdout') is not None:
            request['holdout'] = self._reference_or_body(body.get('holdout'), 'corpus')
        result = select_calibration(request)
        if body.get('register_corpus') and result.get('corpus'):
            record = self.objects.put('corpus', result['corpus'])
            result['corpus_id'] = record['id']
        return result
