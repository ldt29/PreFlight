import os,unittest
import numpy as np
import jax
import jax.numpy as jnp
from pi05_x5_fk import load_chain,link6_in_base

class TestFK(unittest.TestCase):
 def test_chain_and_gradients(self):
  chain=load_chain(os.environ['X5_URDF']);q=jnp.array([.1,-.2,.3,-.4,.5,-.6]);t=np.asarray(link6_in_base(q,chain))
  self.assertTrue(np.isfinite(t).all());np.testing.assert_allclose(t[3], [0,0,0,1],atol=1e-6)
  j=np.asarray(jax.jacrev(lambda v:link6_in_base(v,chain)[:3,3])(q));eps=1e-3
  finite=np.column_stack([(np.asarray(link6_in_base(q.at[i].add(eps),chain))[:3,3]-np.asarray(link6_in_base(q.at[i].add(-eps),chain))[:3,3])/(2*eps) for i in range(6)])
  np.testing.assert_allclose(j,finite,atol=1e-4,rtol=1e-3)
 def test_shape(self):
  chain=load_chain(os.environ['X5_URDF'])
  with self.assertRaises(ValueError):link6_in_base(jnp.zeros(7),chain)
if __name__=='__main__':unittest.main()
