"""Dreamer-style continuous RSSM dynamics, without actor/critic or reward learning."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .world import SceneDecoder,world_loss


def control(actions,dt,speed):
    return torch.cat([actions[:,:1]/5,actions[:,1:2],dt[:,None],speed[:,None]/20],-1)


def stack_predictions(frames):
    return {key:torch.stack([frame[i] for frame in frames],1)
            for i,key in enumerate(('rgb','tokens','mask_logits','ego'))}


def image_gradient_loss(prediction,target):
    dx=(prediction[..., :,1:]-prediction[..., :,:-1])-(target[..., :,1:]-target[..., :,:-1])
    dy=(prediction[...,1:,:]-prediction[...,:-1,:])-(target[...,1:,:]-target[...,:-1,:])
    return (dx.abs().mean()+dy.abs().mean())*.5


class RSSMWorldModel(SceneDecoder):
    def __init__(self,hidden=96,use_geometry=True,stochastic=32,kl_weight=0.1,
                 kl_balance=0.8,free_nats=1.0,decoder='legacy',open_loop_weight=0.,rgb_weight=0.,flow_weight=0.,ego_mode='residual',appearance_scale=1.,gradient_weight=0.,projection_samples=1,normalize_visibility=False,hybrid_fill=False):
        super().__init__(hidden,use_geometry)
        if ego_mode not in ('residual','analytic'):raise ValueError('invalid ego mode')
        self.ego_mode=ego_mode
        if gradient_weight<0:raise ValueError('invalid gradient loss weight')
        self.gradient_weight=gradient_weight
        if stochastic<1 or kl_weight<0 or not 0<=kl_balance<=1 or free_nats<0:
            raise ValueError('invalid RSSM configuration')
        if decoder not in ('legacy','spatial','multiscale','projective') or open_loop_weight<0 or rgb_weight<0 or flow_weight<0:raise ValueError('invalid decoder/loss options')
        if flow_weight and decoder=='legacy':raise ValueError('flow regularization requires spatial decoder')
        self.flow_weight=flow_weight
        self.decoder_kind=decoder;self.open_loop_weight=open_loop_weight;self.rgb_weight=rgb_weight
        if decoder!='legacy':
            from .spatial import SpatialDecoder,MultiscaleDecoder
            if decoder=='projective':
                from .projective import ProjectiveDecoder
                self.spatial_decoder=ProjectiveDecoder(hidden,projection_samples,normalize_visibility,hybrid_fill)
            else:
                self.spatial_decoder=MultiscaleDecoder(hidden,appearance_scale) if decoder=='multiscale' else SpatialDecoder(hidden)
            del self.image_decoder
            nn.init.zeros_(self.ego_decoder[-1].weight);nn.init.zeros_(self.ego_decoder[-1].bias)
        self.stochastic=stochastic;self.kl_weight=kl_weight
        self.kl_balance=kl_balance;self.free_nats=free_nats
        # Dreamer-style recurrent deterministic state and stochastic latent state.
        self.dynamics=nn.GRUCell(stochastic+4,hidden)
        self.prior=nn.Sequential(nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,2*stochastic))
        self.posterior=nn.Sequential(nn.Linear(hidden+113,hidden),nn.SiLU(),nn.Linear(hidden,2*stochastic))
        self.feature=nn.Sequential(nn.Linear(hidden+stochastic,hidden),nn.SiLU())

    @staticmethod
    def distribution(raw):
        mean,scale=raw.float().chunk(2,-1)
        return mean, F.softplus(scale)+0.1

    @staticmethod
    def draw(stats,sample=True,generator=None):
        mean,std=stats
        if not sample:return mean
        noise=torch.randn(mean.shape,device=mean.device,dtype=mean.dtype,generator=generator)
        return mean+std*noise

    def observe(self,observation,*,sample=True,generator=None):
        # Common observer strictly accepts historical fields only.
        required={'rgb','tokens','mask','speed'}
        if not required<=set(observation) or set(observation)-required-{'history_actions','history_dt'}:raise ValueError('unexpected observation fields')
        b,t=observation['rgb'].shape[:2]
        h=observation['rgb'].new_zeros(b,self.hidden)
        z=h.new_zeros(b,self.stochastic)
        for i in range(t):
            # Legacy checkpoints retain zero unknown historical controls.
            # Spatial models use only transitions strictly inside the observed history.
            features=self.encode_frame(*(observation[k][:,i] for k in ('rgb','tokens','mask','speed')))
            unknown=h.new_zeros(b,4);unknown[:,-1]=observation['speed'][:,i]/20
            if self.decoder_kind!='legacy' and i>0 and 'history_actions' in observation and 'history_dt' in observation:
                unknown=control(observation['history_actions'][:,i-1],observation['history_dt'][:,i-1],observation['speed'][:,i-1])
            h=self.dynamics(torch.cat([z.to(h.dtype),unknown],-1),h)
            z=self.draw(self.distribution(self.posterior(torch.cat([h,features],-1))),sample,generator)
        state=self.scene_state(observation,h)
        state.update(stochastic=z,anchor=observation['rgb'][:,-1],previous=observation['rgb'][:,-2] if t>1 else observation['rgb'][:,-1])
        return state

    def _roll(self,state,actions,dt,*,sample=True,generator=None,target=None):
        self.validate_condition(actions,dt)
        h=state['hidden'];z=state['stochastic'];image=state['rgb'];tokens=state['tokens'];speed=state['speed']
        frames=[];kls=[];flows=[];renders=[];supports=[];priors_rgb=[];fallback_flows=[];trusts=[];pose=h.new_zeros(h.shape[0],3);motion=h.new_zeros(h.shape[0],4)
        for i in range(actions.shape[1]):
            a=actions[:,i];delta=dt[:,i]
            h=self.dynamics(torch.cat([z.to(h.dtype),control(a,delta,speed)],-1),h)
            prior=self.distribution(self.prior(h))
            stats=prior
            if target is not None:
                next_speed=(speed+a[:,0].clamp(-8,8)*delta.clamp(1e-3,2)).clamp(0,45)
                features=self.encode_frame(target['rgb'][:,i],target['tokens'][:,i],target['mask'][:,i],next_speed)
                stats=self.distribution(self.posterior(torch.cat([h,features],-1)))
                kls.append(self.balanced_kl(stats,prior))
            z=self.draw(stats,sample,generator)
            feature=self.feature(torch.cat([h,z.to(h.dtype)],-1))
            if self.decoder_kind!='legacy':
                motion=motion+torch.stack([speed*delta/10,a[:,0]*delta/5,a[:,1]*delta,delta],-1)
                if self.decoder_kind=='projective':
                    from .world import warp_gaussians
                    _,_,step=warp_gaussians(state['tokens'],speed,a,delta)
                    yaw=pose[:,2]
                    pose=pose+torch.stack([yaw.cos()*step[:,0]-yaw.sin()*step[:,1],yaw.sin()*step[:,0]+yaw.cos()*step[:,1],step[:,2]],-1)
                    decoded=self.spatial_decoder(feature,state['previous'],state['anchor'],motion,state['tokens'],state['mask'],pose)
                    image,flow,render,support,prior_rgb=decoded[:5]
                    if len(decoded)>5:
                        fallback_flows.append(decoded[5]);trusts.append(decoded[6])
                    renders.append(render);supports.append(support);priors_rgb.append(prior_rgb)
                elif self.decoder_kind=='multiscale':
                    image,flow=self.spatial_decoder(feature,state['previous'],state['anchor'],motion,state['tokens'],state['mask'])
                else:
                    image,flow=self.spatial_decoder(feature,state['previous'],state['anchor'],motion)
                flows.append(flow)
                tokens,mask,ego,speed=self.decode_geometry(feature,tokens,speed,a,delta)
            else:
                image,tokens,mask,ego,speed=self.decode_step(feature,image,tokens,speed,a,delta)
            frames.append((image,tokens,mask,ego))
        prediction=stack_predictions(frames)
        if flows:prediction['flow']=torch.stack(flows,1)
        if fallback_flows:
            prediction['fallback_flow']=torch.stack(fallback_flows,1)
            prediction['geometry_trust']=torch.stack(trusts,1)
        if renders:
            prediction['warp_rgb']=torch.stack(renders,1)
            prediction['render_support']=torch.stack(supports,1)
            prediction['projective_prior_rgb']=torch.stack(priors_rgb,1)
        return prediction,kls

    def rollout(self,state,actions,dt,*,sample=True,generator=None):
        # Future observations cannot be passed to this interface.
        return self._roll(state,actions,dt,sample=sample,generator=generator)[0]

    def balanced_kl(self,posterior,prior):
        qm,qs=posterior;pm,ps=prior
        def kl(mq,sq,mp,sp):
            return (torch.log(sp/sq)+(sq.square()+(mq-mp).square())/(2*sp.square())-.5).sum(-1)
        dynamics=kl(qm.detach(),qs.detach(),pm,ps).clamp_min(self.free_nats)
        representation=kl(qm,qs,pm.detach(),ps.detach()).clamp_min(self.free_nats)
        return (self.kl_balance*dynamics+(1-self.kl_balance)*representation).mean()

    def training_loss(self,observation,actions,dt,target):
        prediction,kls=self._roll(self.observe(observation),actions,dt,target=target)
        reconstruction,logs=world_loss(prediction,target)
        kl=torch.stack(kls).mean()
        rgb_aux=F.mse_loss(prediction['rgb'],target['rgb'])
        total=reconstruction+self.kl_weight*kl+self.rgb_weight*rgb_aux
        if self.gradient_weight:
            gradient=image_gradient_loss(prediction['rgb'],target['rgb'])
            total=total+self.gradient_weight*gradient
            logs['posterior_gradient_l1']=float(gradient.detach())
        if self.flow_weight:
            from .spatial import flow_regularizer
            flow_loss=flow_regularizer(prediction['flow'])
            if 'fallback_flow' in prediction:flow_loss=.5*(flow_loss+flow_regularizer(prediction['fallback_flow']))
            total=total+self.flow_weight*flow_loss
            logs['posterior_flow_regularizer']=float(flow_loss.detach())
        if self.open_loop_weight:
            imagined=self(observation,actions,dt)
            open_loss,open_logs=world_loss(imagined,target)
            open_rgb=F.mse_loss(imagined['rgb'],target['rgb'])
            total=total+self.open_loop_weight*(open_loss+self.rgb_weight*open_rgb)
            if self.gradient_weight:
                gradient=image_gradient_loss(imagined['rgb'],target['rgb'])
                total=total+self.open_loop_weight*self.gradient_weight*gradient
                logs['prior_gradient_l1']=float(gradient.detach())
            if self.flow_weight:
                flow_loss=flow_regularizer(imagined['flow'])
                if 'fallback_flow' in imagined:flow_loss=.5*(flow_loss+flow_regularizer(imagined['fallback_flow']))
                total=total+self.open_loop_weight*self.flow_weight*flow_loss
                logs['prior_flow_regularizer']=float(flow_loss.detach())
            logs.update(open_loop_reconstruction=float(open_loss.detach()),open_loop_rgb_l1=open_logs['rgb_l1'])
        logs.update(rgb_mse=float(rgb_aux.detach()))
        logs.update(reconstruction=float(reconstruction.detach()),kl=float(kl.detach()),total=float(total.detach()))
        return total,logs

    def encode_frame(self,rgb,tokens,mask,speed):
        image=self.image_encoder(rgb)
        token=self.token_encoder(tokens)
        token=(token*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        if not self.use_geometry:token=torch.zeros_like(token)
        return torch.cat([image,token,speed[:,None]/20],-1)

    @staticmethod
    def validate_condition(actions,dt):
        if actions.ndim!=3 or actions.shape[-1]!=2 or dt.shape!=actions.shape[:2] or actions.shape[1]<1:
            raise ValueError('scenario must have actions [B,H,2], dt [B,H] with H >= 1')

    def forward(self,observation,actions,dt,*,sample=True,generator=None):
        return self.rollout(self.observe(observation,sample=sample,generator=generator),
                            actions,dt,sample=sample,generator=generator)

    def sample_predictions(self,observation,actions,dt,count=5,seed=42):
        if count<1:raise ValueError('count must be positive')
        generator=torch.Generator(device=actions.device).manual_seed(seed)
        samples=[self(observation,actions,dt,generator=generator) for _ in range(count)]
        return {key:torch.stack([item[key] for item in samples]) for key in samples[0]}
