"""Orchestrate the artifact lineage across public operations."""
from pathlib import Path

from quartzferry.berth import release, serve
from quartzferry.berth.revisions import Revisions
from quartzferry.corpus import catalog
from quartzferry.graph import model
from quartzferry.precision import fit, plan
from quartzferry.storage.database import Database
from quartzferry.storage.objects import Objects
from quartzferry.study import policy, probe, report
from quartzferry.targets import adapt as target_adapt
from quartzferry.targets import qualify as target_qualify
from quartzferry.targets import study as target_study
from quartzferry.targets import probe as target_probe
from quartzferry.targets import publish as target_publish
from quartzferry.targets.specs import SPECS
from quartzferry.targets.store import ReleaseFiles


class Service:
    def __init__(self, path):
        database = Database(path)
        self.objects = Objects(database)
        self.revisions = Revisions(database)
        self.release_files = ReleaseFiles(Path(path).parent / 'releases')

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

    # ---- dual edge-runner targets ---------------------------------------

    def targets(self):
        return [spec.public() for spec in SPECS.values()]

    def target_adapt(self, body):
        target_id = body.get('target')
        plan_id = body.get('plan')
        compiled = self.objects.get('plan', plan_id)
        graph = self.objects.get('graph', compiled['graph'])
        lineage = {'graph': compiled['graph'], 'fit': compiled['fit'], 'plan': plan_id}
        result = target_adapt.adapt_target(graph, compiled, target_id, body.get('options'), lineage)
        if result['outcome'] == 'blocked':
            return result
        record = self.objects.put('target_release', result['release'])
        release_file = self.release_files.write(record['id'], target_id, result['release'])
        return {'outcome': 'release', 'target': target_id, 'release': record,
                'release_file': str(release_file), 'report': result['report']}

    def target_suggest(self, body):
        plan_id = body.get('plan')
        compiled = self.objects.get('plan', plan_id)
        graph = self.objects.get('graph', compiled['graph'])
        return target_adapt.suggest_b_remediation(graph, compiled)

    def target_study(self, body):
        release_id, holdout_id = body.get('release'), body.get('holdout')
        release = self.objects.get('target_release', release_id)
        holdout = self.objects.get('corpus', holdout_id)
        fit_record = self.objects.get('fit', release['lineage']['fit'])
        fit_corpus = self.objects.get('corpus', fit_record['corpus'])
        graph = self.objects.get('graph', release['lineage']['graph'])
        study = target_study.build(graph, release, fit_corpus, holdout, release_id, holdout_id)
        return self.objects.put('target_study', study)

    def target_qualify(self, body):
        study_id = body.get('study')
        study = self.objects.get('target_study', study_id)
        verdict = target_qualify.evaluate(study, study_id, body)
        return self.objects.put('target_qualification', verdict)

    def target_probe(self, study_id, row_id):
        study = self.objects.get('target_study', study_id)
        release = self.objects.get('target_release', study['release'])
        holdout = self.objects.get('corpus', study['holdout'])
        graph = self.objects.get('graph', release['lineage']['graph'])
        return target_probe.probe(graph, release, holdout, row_id, study['release'])

    def target_activate(self, body):
        return target_publish.activate_target(self.objects, self.revisions, body)

    def target_score(self, body):
        return target_publish.score_target(self.objects, self.revisions, body)

    def target_verify(self, name):
        return target_publish.verify_channel(self.objects, self.revisions, name)
