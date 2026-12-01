"""Spatial history-conditioned decoder for action-conditioned open-loop prediction."""
import torch
from torch import nn
import torch.nn.functional as F


class SpatialDecoder(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        self.condition=nn.Sequential(nn.Linear(hidden+4,32),nn.SiLU(),nn.Linear(32,16))
        self.encoder=nn.Sequential(nn.Conv2d(22,32,3,1,1),nn.SiLU(),
            nn.Conv2d(32,48,3,2,1),nn.SiLU(),nn.Conv2d(48,64,3,2,1),nn.SiLU())
        self.decoder=nn.Sequential(nn.Conv2d(64,48,3,1,1),nn.SiLU(),
            nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),
            nn.Conv2d(48,32,3,1,1),nn.SiLU(),
            nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),
            nn.Conv2d(32,5,3,1,1))
        nn.init.zeros_(self.decoder[-1].weight);nn.init.zeros_(self.decoder[-1].bias)

    def forward(self,feature,previous,anchor,motion):
        b,_,h,w=anchor.shape
        condition=self.condition(torch.cat([feature,motion],-1))[:,:,None,None].expand(-1,-1,h,w)
        raw=self.decoder(self.encoder(torch.cat([previous,anchor,condition],1)))
        flow=torch.tanh(raw[:,:2])*raw.new_tensor([24.,8.])[None,:,None,None]
        yy,xx=torch.meshgrid(torch.arange(h,device=anchor.device),torch.arange(w,device=anchor.device),indexing='ij')
        grid=torch.stack([2*(xx[None]+flow[:,0])/(w-1)-1,2*(yy[None]+flow[:,1])/(h-1)-1],-1)
        warped=F.grid_sample(anchor,grid,mode='bilinear',padding_mode='border',align_corners=True)
        rgb=(warped+0.1*torch.tanh(raw[:,2:])).clamp(0,1)
        return rgb,flow


def flow_regularizer(flow):
    """Pixel-space smoothness, curvature and local orientation preservation.

    A positive determinant is a local check only, not a guarantee against global
    occlusion or a physically correct scene flow.
    """
    dx=flow[..., :, 1:]-flow[..., :, :-1]
    dy=flow[..., 1:, :]-flow[..., :-1, :]
    smooth=dx.abs().mean()+dy.abs().mean()
    curvature=(dx[..., :, 1:]-dx[..., :, :-1]).abs().mean()+(dy[..., 1:, :]-dy[..., :-1, :]).abs().mean()
    # Inverse map (x+u, y+v), derivatives on common top-left pixel cells.
    ux,vx=dx[...,0,:,:],dx[...,1,:,:]
    uy,vy=dy[...,0,:,:],dy[...,1,:,:]
    det=(1+ux[...,:-1,:])*(1+vy[...,:,:-1])-vx[...,:-1,:]*uy[...,:,:-1]
    return smooth+curvature+5*F.relu(0.1-det).mean()
