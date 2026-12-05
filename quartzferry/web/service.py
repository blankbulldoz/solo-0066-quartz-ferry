"""Orchestrate the artifact lineage across public operations."""
from quartzferry.berth import release, serve
from quartzferry.berth.revisions import Revisions
from quartzferry.corpus import catalog
from quartzferry.graph import model
from quartzferry.graph.floating import winner
from quartzferry.mixed import runner, search
from quartzferry.precision import fit, plan
from quartzferry.storage.database import Database
from quartzferry.storage.objects import Objects
from quartzferry.study import policy, probe, report
from quartzferry.values import Rejected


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

    def mixplan(self, body):
        graph_id, fit_id, holdout_id = body.get('graph'), body.get('fit'), body.get('holdout')
        graph = self.objects.get('graph', graph_id)
        fit_record = self.objects.get('fit', fit_id)
        if fit_record['graph'] != graph_id:
            raise Rejected('尺度表与计算图实例不匹配')
        fit_corpus = self.objects.get('corpus', fit_record['corpus'])
        holdout = self.objects.get('corpus', holdout_id)
        scales = {name: datum['scale'] for name, datum in fit_record['ranges'].items()}
        request = search.parse_request(graph, fit_corpus, holdout, body)
        result = search.search(graph, holdout, scales, request)
        if result['status'] not in ('selected', 'truncated'):
            return {'status': result['status'], 'exhaustive': result['exhaustive'],
                    'space': result['space'], 'examined': result['examined'], 'cap': result['cap'],
                    'over_budget': result['over_budget'], 'failed_policy': result['failed_policy'],
                    'budget': result['budget'], 'graph': graph_id, 'fit': fit_id, 'holdout': holdout_id}
        manifest = runner.build_manifest(graph, graph_id, fit_id, scales, result, request)
        stored = self.objects.put('mixed_plan', manifest)
        return {'id': stored['id'], 'status': stored['selection']['status'],
                'exhaustive': result['exhaustive'], 'optimal': stored['selection']['optimal'],
                'space': result['space'], 'examined': result['examined'], 'cap': result['cap'],
                'over_budget': result['over_budget'], 'failed_policy': result['failed_policy'],
                'bill': stored['bill'], 'assignment': stored['assignment'],
                'precision_sequence': stored['precision_sequence'],
                'selection': stored['selection']}

    def mixrun(self, body):
        plan_id = body.get('mixed_plan')
        manifest = self.objects.get('mixed_plan', plan_id)
        graph = self.objects.get('graph', manifest['graph'])
        result = runner.execute(graph, manifest, body.get('features'))
        return {'mixed_plan': plan_id, **result,
                'class': manifest['labels'][winner(result['logits'])]}
