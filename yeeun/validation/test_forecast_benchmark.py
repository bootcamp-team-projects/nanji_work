import unittest
import numpy as np
import pandas as pd
from forecast_benchmark import make_examples, split_examples,run

class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        t=pd.date_range('2026-01-01',periods=360,freq='h')
        self.data=pd.DataFrame({'datetime':t,'hourly_share':.5+.3*np.sin(np.arange(len(t))*2*np.pi/24)})
    def test_target_exactly_one_hour_ahead(self):
        x=make_examples(self.data.iloc[::-1])
        i=x.index[0]
        actual=self.data.set_index('datetime').loc[i+pd.Timedelta(hours=1),'hourly_share']
        self.assertEqual(x.loc[i,'target'],actual)
        self.assertEqual(x.loc[i,'current'],self.data.set_index('datetime').loc[i,'hourly_share'])
    def test_missing_hour_not_bridged(self):
        gap=self.data.datetime.iloc[100]
        x=make_examples(self.data.drop(index=100))
        self.assertNotIn(gap-pd.Timedelta(hours=1),x.index)
    def test_split_purge(self):
        train,val,test=split_examples(make_examples(self.data))
        self.assertLess(train.index[-1]+pd.Timedelta(hours=1),val.index[0])
        self.assertLess(val.index[-1]+pd.Timedelta(hours=1),test.index[0])
    def test_benchmark(self):
        r=run(self.data,data_kind='synthetic')
        self.assertEqual(r['horizon_hours'],1)
        self.assertEqual(r['data_kind'],'synthetic')
        self.assertIn('persistence',r['test'])
    def test_duplicate(self):
        with self.assertRaises(ValueError):
            make_examples(pd.concat([self.data,self.data.iloc[:1]]))
