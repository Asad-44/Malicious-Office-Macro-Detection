"""Unit tests of the pipeline (no macro execution; synthetic numeric fixture only)."""
import unittest
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from run_experiments import build_model, binary_metrics, FEATURES, PAPER, MODELS

class TestPipeline(unittest.TestCase):
    def test_feature_partitions(self):
        self.assertEqual(FEATURES['Obfuscation'],slice(0,77))
        self.assertEqual(FEATURES['Keywords'],slice(77,123))
        self.assertEqual(FEATURES['Combined'],slice(0,123))
    def test_model_parameters(self):
        rf=build_model('RF',42); svm=build_model('SVM',42); knn=build_model('KNN',42); mlp=build_model('MLP',42)
        self.assertEqual(rf.n_estimators,100); self.assertEqual(rf.random_state,42)
        self.assertEqual(svm.named_steps['model'].kernel,'rbf')
        self.assertEqual(knn.named_steps['model'].n_neighbors,3)
        self.assertEqual(mlp.hidden_layer_sizes,(150,)); self.assertEqual(mlp.max_iter,500)
        for p in (svm,knn): self.assertIsInstance(p,Pipeline); self.assertIsInstance(p.named_steps['scale'],StandardScaler)
    def test_train_only_scaler(self):
        x=np.array([[0,1],[1,2],[2,3],[4,5]],dtype=float); y=np.array([0,0,1,1]); heldout=np.array([[300,500]])
        p=build_model('SVM',42); p.fit(x,y); p.predict(heldout)
        np.testing.assert_allclose(p.named_steps['scale'].mean_,x.mean(axis=0))
    def test_metrics(self):
        r=binary_metrics(np.array([0,0,1,1,1]),np.array([0,1,1,1,0]))
        self.assertEqual((r['tn'],r['fp'],r['fn'],r['tp']),(1,1,1,2)); self.assertAlmostEqual(r['far'],.5); self.assertAlmostEqual(r['f1'],2/3); self.assertAlmostEqual(r['recall'],2/3); self.assertAlmostEqual(r['precision'],2/3); self.assertAlmostEqual(r['accuracy'],.6)
    def test_fold_coverage(self):
        x=np.arange(120).reshape(60,2); y=np.repeat([0,1],30); visits=np.zeros(60,int)
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=42).split(x,y):
            self.assertFalse(set(tr)&set(te)); self.assertEqual(len(te),12); self.assertEqual(sum(y[te]),6); visits[te]+=1
        np.testing.assert_array_equal(visits,np.ones(60))
    def test_all_paper_configurations(self):
        self.assertEqual(set(PAPER),{(a,b) for a in MODELS for b in FEATURES})
        self.assertTrue(all(len(v)==6 for v in PAPER.values()))

if __name__=='__main__': unittest.main()
