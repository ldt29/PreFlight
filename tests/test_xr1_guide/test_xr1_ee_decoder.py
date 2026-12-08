import torch
from xr1_ee_decoder import decode_ee_path

def test_scale_clipping_and_gradient():
    x=torch.zeros(1,2,12,requires_grad=True)
    with torch.no_grad():x[0,0,0]=.5;x[0,1,0]=2.
    y=decode_ee_path(x,[1,2,3],torch.zeros(12),torch.ones(12),.5)
    assert torch.allclose(y[0,:,0],torch.tensor([1.0125,1.0375]))
    y.sum().backward();assert x.grad[0,0,0]>0 and torch.isfinite(x.grad).all()
