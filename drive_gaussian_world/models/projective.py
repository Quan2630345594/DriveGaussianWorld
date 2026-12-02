"""Sparse-DGGT-depth guided static-scene projection with conservative image repair.

This rasterizes an interpolated depth map, not dense Gaussian splatting. Intrinsics
are estimated from cached ray/point correspondences, so calibration is approximate.
"""
import torch
from torch import nn
import torch.nn.functional as F


def depth_and_intrinsics(tokens,mask,height,width):
    """Fit normalized pinhole intrinsics from known 4x16 sampling rays."""
    b=tokens.shape[0];valid=mask.float();z=tokens[:,:,2]*40
    yy,xx=torch.meshgrid((torch.arange(4,device=tokens.device)+.5)/4,
                         (torch.arange(16,device=tokens.device)+.5)/16,indexing='ij')
    def fit(ratio,pixel,fallback_f):
        n=valid.sum(1).clamp_min(1)
        mx=(ratio*valid).sum(1)/n;my=(pixel[None]*valid).sum(1)/n
        var=((ratio-mx[:,None]).square()*valid).sum(1)/n
        cov=((ratio-mx[:,None])*(pixel[None]-my[:,None])*valid).sum(1)/n
        focal=cov/var.clamp_min(1e-8);center=my-focal*mx
        good=(valid.sum(1)>=6)&(var>1e-6)&(focal>.1)&(focal<8)&(center>-.5)&(center<1.5)
        focal=torch.where(good,focal,torch.full_like(focal,fallback_f))
        center=torch.where(good,center,torch.full_like(center,.5))
        return focal,center,good
    fx,cx,gx=fit(tokens[:,:,0]/tokens[:,:,2].clamp_min(.025),xx.flatten(),.6)
    fy,cy,gy=fit(tokens[:,:,1]/tokens[:,:,2].clamp_min(.025),yy.flatten(),2.)
    weights=F.interpolate(valid.reshape(b,1,4,16),size=(height,width),mode='bilinear',align_corners=False)
    inv=F.interpolate((valid/z.clamp(1,80)).reshape(b,1,4,16),size=(height,width),mode='bilinear',align_corners=False)
    depth=(weights/inv.clamp_min(1e-6)).clamp(1,80)
    support=(weights>.25)&gx[:,None,None,None]&gy[:,None,None,None]
    return depth,torch.stack([fx,fy,cx,cy],-1),support


def project_image(anchor,tokens,mask,pose,samples=1):
    """Forward bilinear splat with a sparse z-buffer and explicit missing support.

    pose is cumulative [forward,left,yaw] in the anchor vehicle frame. Assumes
    camera/vehicle axes coincide up to optical right/down/forward convention.
    """
    b,_,h,w=anchor.shape
    if samples not in (1,2,3,4):raise ValueError('projection samples must be 1..4')
    source=F.interpolate(anchor,scale_factor=samples,mode='nearest') if samples>1 else anchor
    sh,sw=source.shape[-2:]
    depth,intrinsic,valid=depth_and_intrinsics(tokens,mask,sh,sw)
    fx,fy,cx,cy=[v[:,None] for v in intrinsic.unbind(-1)]
    yy,xx=torch.meshgrid(torch.arange(sh,device=anchor.device),torch.arange(sw,device=anchor.device),indexing='ij')
    u=(xx.flatten()[None]+.5)/sw;v=(yy.flatten()[None]+.5)/sh
    z=depth.flatten(1);x=(u-cx)/fx*z;y=(v-cy)/fy*z
    forward,left,yaw=[a[:,None] for a in pose.unbind(-1)]
    x=x+left;z=z-forward;c=yaw.cos();s=yaw.sin()
    new_x=c*x+s*z;new_z=-s*x+c*z
    projected_u=(fx*new_x/new_z.clamp_min(.1)+cx)*w-.5
    projected_v=(fy*y/new_z.clamp_min(.1)+cy)*h-.5
    x0=projected_u.floor();y0=projected_v.floor();rx=projected_u-x0;ry=projected_v-y0
    neighbors=[(0,0,(1-rx)*(1-ry)),(1,0,rx*(1-ry)),(0,1,(1-rx)*ry),(1,1,rx*ry)]
    if samples>1:
        # Supersampled pixel footprints: nearest bins approximate area coverage
        # without the fixed target-pixel kernel leaving magnification holes.
        x0=projected_u.round();y0=projected_v.round();neighbors=[(0,0,torch.ones_like(rx))]
    indices=[];weights=[];depths=[]
    for dx,dy,weight in neighbors:
        px=x0+dx;py=y0+dy
        good=valid.flatten(1)&(new_z>1)&(px>=0)&(px<w)&(py>=0)&(py<h)&(weight>1e-6)
        indices.append((py.clamp(0,h-1)*w+px.clamp(0,w-1)).long())
        weights.append(weight*good);depths.append(torch.where(good,new_z,torch.full_like(new_z,float('inf'))))
    index=torch.cat(indices,1);weight=torch.cat(weights,1);distance=torch.cat(depths,1)
    nearest=anchor.new_full((b,h*w),float('inf'))
    nearest.scatter_reduce_(1,index,distance,reduce='amin',include_self=True)
    visible=distance<=nearest.gather(1,index)+.5
    weight=weight*visible
    normalization=anchor.new_zeros(b,1,h*w)
    normalization.scatter_add_(2,index[:,None],weight[:,None])
    color=anchor.new_zeros(b,3,h*w)
    color.scatter_add_(2,index[:,None].expand(-1,3,-1),source.flatten(2).repeat(1,1,len(neighbors))*weight[:,None])
    color=color/normalization.clamp_min(1e-6)
    support=(normalization>1e-5).to(anchor.dtype)
    return color.reshape(b,3,h,w),support.reshape(b,1,h,w)


class ProjectiveDecoder(nn.Module):
    def __init__(self,hidden,projection_samples=1,normalize_visibility=False,hybrid_fill=False):
        super().__init__()
        self.projection_samples=projection_samples
        self.normalize_visibility=normalize_visibility
        self.hybrid_fill=hybrid_fill
        self.condition=nn.Sequential(nn.Linear(hidden+4,32),nn.SiLU(),nn.Linear(32,16))
        self.full=nn.Sequential(nn.Conv2d(43,32,3,1,1),nn.SiLU(),nn.Conv2d(32,32,3,1,1),nn.SiLU())
        self.down=nn.Sequential(nn.Conv2d(32,48,3,2,1),nn.SiLU(),nn.Conv2d(48,64,3,2,1),nn.SiLU())
        self.refine=nn.Sequential(nn.Conv2d(96,48,3,1,1),nn.SiLU(),nn.Conv2d(48,8 if hybrid_fill else 5,3,1,1))
        nn.init.zeros_(self.refine[-1].weight);nn.init.zeros_(self.refine[-1].bias)

    def forward(self,feature,previous,anchor,motion,tokens,mask,pose):
        b,_,h,w=anchor.shape
        # Geometry inputs and given motion are observations/conditions, no trainable rendering parameters.
        with torch.no_grad():render,support=project_image(anchor.float(),tokens.float(),mask,pose.float(),self.projection_samples)
        condition=self.condition(torch.cat([feature,motion],-1))[:,:,None,None].expand(-1,-1,h,w)
        valid=mask.to(tokens.dtype)
        geom=torch.cat([tokens*valid[:,:,None],valid[:,:,None]],-1).transpose(1,2).reshape(b,17,4,16)
        geom=F.interpolate(geom,size=(h,w),mode='bilinear',align_corners=False)
        full=self.full(torch.cat([previous,anchor,condition,geom,render,support],1))
        coarse=F.interpolate(self.down(full),size=(h,w),mode='bilinear',align_corners=False)
        raw=self.refine(torch.cat([coarse,full],1))
        flow=raw[:,:2].tanh()*raw.new_tensor([4.,2.])[None,:,None,None]
        yy,xx=torch.meshgrid(torch.arange(h,device=anchor.device),torch.arange(w,device=anchor.device),indexing='ij')
        grid=torch.stack([2*(xx[None]+flow[:,0])/(w-1)-1,2*(yy[None]+flow[:,1])/(h-1)-1],-1)
        # A missing geometric input removes the projective prior, while keeping
        # the SAME learned residual sampler active on an identity image base.
        available=mask.any(1)[:,None,None,None]
        render=torch.where(available,render,anchor)
        support=torch.where(available,support,torch.ones_like(support))
        prior_rgb=support*render+(1-support)*anchor
        corrected=F.grid_sample(render,grid,padding_mode='zeros',align_corners=True)
        visibility=F.grid_sample(support,grid,padding_mode='zeros',align_corners=True).clamp(0,1)
        if self.normalize_visibility:
            # Sampling zero-filled holes produces premultiplied colors. Recover
            # visible color before blending once with the missing-region fill.
            corrected=corrected/visibility.clamp_min(1e-6)
        visible_rgb=(corrected+.1*raw[:,2:5].tanh()).clamp(0,1)
        if self.hybrid_fill:
            fallback_flow=raw[:,5:7].tanh()*raw.new_tensor([24.,8.])[None,:,None,None]
            fallback_grid=torch.stack([2*(xx[None]+fallback_flow[:,0])/(w-1)-1,
                                       2*(yy[None]+fallback_flow[:,1])/(h-1)-1],-1)
            fallback=F.grid_sample(anchor,fallback_grid,padding_mode='border',align_corners=True)
            fallback=(fallback+.1*raw[:,2:5].tanh()).clamp(0,1)
            # Trust is learned only from historical features and the scenario.
            # With missing geometry, the same-capacity head uses anchor sampling.
            trust=visibility*raw[:,7:8].sigmoid()*available.to(visibility.dtype)
            rgb=trust*visible_rgb+(1-trust)*fallback
            return rgb,flow,corrected,visibility,prior_rgb,fallback_flow,trust
        fill=raw[:,2:5].sigmoid()
        rgb=visibility*visible_rgb+(1-visibility)*fill
        return rgb,flow,corrected,visibility,prior_rgb
