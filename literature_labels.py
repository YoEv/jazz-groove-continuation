"""Explicit literature-derived rhythm labels, with causal input boundaries.

Desain 1992: sum basic ratio-expectancy over ALL recent implicit intervals.
C/D Gaussian parameterization is OUR documented adaptation, not fitted listener
ratings. Smith & Honing 2008b: 200 Hz Morlet/CWT seed ridge profile; 2008a:
ridge-presence/tempo preference. Cannon 2021: PIPPET filtering Eq. 2–3.
PIPPET template construction from the isolated seed is OUR task adaptation.
These are timing labels, not a joint note-quality model and not an RL trainer.
"""
from functools import lru_cache
import math
import numpy as np
try:
    from numba import njit
except ImportError:
    def njit(*args,**kwargs):return lambda function:function

VERSION='literature-rhythm-v4'


@lru_cache(maxsize=1)
def cwt_bank():
    # 2008b Eq.4 angular omega0=6.2. 2008a prints a different convention;
    # do not silently multiply this angular value by another 2*pi.
    rate=200;size=1000;nfft=4096;omega=6.2
    periods=.04*2**(np.arange(113)/16)
    dilation=omega*periods*rate/(2*np.pi)
    lag=np.arange(-size+1,size)
    u=lag[None,:]/dilation[:,None]
    kernels=np.exp(-.5*u*u+1j*omega*u)/np.sqrt(dilation[:,None])
    return periods,np.fft.fft(kernels,nfft,axis=1),size,nfft


def cwt_seed_profile(onsets):
    onsets=np.asarray(onsets,float)
    if np.any((onsets<0)|(onsets>=5)):raise ValueError('CWT accepts isolated seed onsets only')
    periods,bank,size,nfft=cwt_bank();signal=np.zeros(size)
    locations=np.floor(onsets*200).astype(int)
    signal[locations]=1. # Group simultaneous/200 Hz onsets, no instrument order.
    convolved=np.fft.ifft(bank*np.fft.fft(signal,nfft)[None,:],axis=1)
    magnitude=np.abs(convolved[:,size-1:size-1+size])
    maxima=np.zeros_like(magnitude,dtype=bool)
    maxima[1:-1]=(magnitude[1:-1]>magnitude[:-2])&(magnitude[1:-1]>=magnitude[2:])
    normal=magnitude/np.maximum(magnitude.max(axis=0,keepdims=True),1e-12)
    presence=np.mean(normal*maxima,axis=1)
    octaves=np.log2(periods/.72);sigma=np.where(periods<.72,1.,2.)
    weighted=presence*np.exp(-.5*(octaves/sigma)**2)
    peaks=np.flatnonzero((weighted[1:-1]>weighted[:-2])&(weighted[1:-1]>=weighted[2:]))+1
    if len(peaks):
        threshold=weighted[peaks].mean()+.5*weighted[peaks].std()
        chosen=peaks[weighted[peaks]>=threshold]
    else:chosen=np.array([],int)
    # Task tactus selection is constrained to 50–240 BPM, not a paper claim.
    valid=np.flatnonzero((periods>=.25)&(periods<=1.2))
    period=float(periods[valid[np.argmax(weighted[valid])]]) if weighted[valid].max()>0 else .5
    return dict(periods=periods,weighted_presence=weighted,selected=chosen,seed_period=period)


def seed_template(onsets,period,end=15.):
    seed=np.unique(np.asarray(onsets,float))
    if np.any((seed<0)|(seed>=5)):raise ValueError('Template may not observe continuation')
    # Twelve phase bins retain straight and triplet subdivisions. Strengths use
    # only seed counts per observed cycle; this fitting rule is task-specific.
    counts=np.zeros(12)
    for time in seed:counts[int(np.rint((time%period)/period*12))%12]+=1
    cycles=5/period;active=np.flatnonzero(counts)
    means=[];strength=[]
    for cycle in range(-4,math.ceil(end/period)+5):
        for index in active:
            means.append((cycle+index/12)*period)
            strength.append(.95*counts[index]/cycles)
    variance=max(.015,.07*period)**2
    return np.asarray(means),np.full(len(means),variance),np.asarray(strength),max(.1,.05*len(seed)/5)


@njit(cache=True)
def moments(mu,V,means,variances,strength,background):
    rate=background;first=background*mu;second=background*(V+mu*mu)
    for index in range(len(means)):
        variance=variances[index];total=variance+V
        weight=strength[index]*math.exp(-.5*(mu-means[index])**2/total)/math.sqrt(2*math.pi*total)
        posterior_mean=(variance*mu+V*means[index])/total
        posterior_variance=variance*V/total
        rate+=weight;first+=weight*posterior_mean
        second+=weight*(posterior_variance+posterior_mean*posterior_mean)
    return rate,first/rate,second/rate


@njit(cache=True)
def pippet_trace(onsets,means,variances,strength,background,period,integration_hz=1000):
    """Pre-observation state at 50 Hz; causal 1 kHz internal integration.

    Eq.3 and author's run_PIPPET variance-centering convention, no simulated
    sensory/phase noise. sigma_phi=.02. Events are observed at the next 1 ms
    boundary, never rounded into the past. Probability is the local-constant
    hazard approximation 1-exp(-Lambda*.02), NOT a calibrated listener rating.
    """
    probability=np.zeros(500);phase=np.zeros(500);uncertainty=np.zeros(500)
    mu=0.;V=max(1e-6,(.05*period)**2);cursor=0;clamps=0
    assert integration_hz>=200 and integration_hz%50==0
    dt=1./integration_hz;seed_ticks=5*integration_hz;output_stride=integration_hz//50
    for tick in range(15*integration_hz):
        now=tick*dt
        rate,event_mu,event_second=moments(mu,V,means,variances,strength,background)
        if tick>=seed_ticks and tick%output_stride==0:
            index=(tick-seed_ticks)//output_stride
            probability[index]=min(1-1e-6,max(1e-6,-math.expm1(-rate*.02)))
            phase[index]=mu;uncertainty[index]=V
        new_mu=mu+dt*(1-rate*(event_mu-mu))
        centered=event_second-2*new_mu*event_mu+new_mu*new_mu
        new_V=V+dt*(.02**2-rate*(centered-V))
        if new_V<1e-9:clamps+=1;new_V=1e-9
        mu=new_mu;V=new_V
        # Event at the end of this integration interval changes future states.
        observed=False
        while cursor<len(onsets) and onsets[cursor]<(tick+1)*dt-1e-10:
            cursor+=1;observed=True
        if observed:
            _,event_mu,event_second=moments(mu,V,means,variances,strength,background)
            mu=event_mu;V=max(1e-9,event_second-mu*mu)
    return probability,phase,uncertainty,clamps


@njit(cache=True)
def desain_trace(onsets):
    """All pairs among 12 recent onset groups, with integer AND divisor peaks.

    C(R,S)=exp(-.5*log2(S)^2)/max(R,1/R), Tpref=.6 s;
    D(R,S)=1/(2*(.12*R)^2). Explicit choices within Desain's framework.
    Attribution fractions refer to interval components, not neural attention.
    """
    raw=np.zeros(500);left=np.full((500,4),-1,np.int32);right=left.copy()
    weights=np.zeros((500,4));residual=np.ones(500)
    for frame in range(500):
        now=5+frame*.02;target=now+.01
        count=np.searchsorted(onsets,now-1e-9,side='left');begin=max(0,count-12)
        entries=np.zeros(66);ls=np.zeros(66,np.int32);rs=ls.copy();number=0
        for j in range(begin+1,count):
            for i in range(begin,j):
                A=onsets[j]-onsets[i];B=target-onsets[j]
                if A<.02 or A>4 or B<=0:continue
                scale=(A+B)/.6;tempo=math.exp(-.5*math.log2(scale)**2)
                value=0.
                for integer in range(1,5):
                    R=float(integer)
                    value+=tempo/R*math.exp(-.5*((A/B-R)/(.12*R))**2)
                    if integer>1:
                        R=1./integer
                        value+=tempo*R*math.exp(-.5*((A/B-R)/(.12*R))**2)
                entries[number]=value;ls[number]=i;rs[number]=j;number+=1
        total=entries.sum();raw[frame]=total
        if total>0:
            order=np.argsort(entries[:number])
            used=0.
            for rank in range(min(4,number)):
                index=order[number-1-rank];fraction=entries[index]/total
                left[frame,rank]=ls[index];right[frame,rank]=rs[index];weights[frame,rank]=fraction;used+=fraction
            residual[frame]=max(0.,1-used)
    return raw,left,right,weights,residual


def labels_from_onsets(onsets):
    times=np.unique(np.asarray(onsets,float))
    if np.any((times<0)|(times>=15)) or not np.isfinite(times).all():raise ValueError('Invalid window onsets')
    seed=times[times<5];profile=cwt_seed_profile(seed)
    template=seed_template(seed,profile['seed_period'])
    probability,phase,var,clamps=pippet_trace(times,*template,profile['seed_period'])
    raw,left,right,weights,residual=desain_trace(times)
    assert np.isfinite(probability).all() and np.isfinite(var).all() and (var>0).all()
    if clamps:raise ValueError('PIPPET integration unstable; lower dt before training')
    observed=np.zeros(500,dtype=np.uint8)
    frames=np.minimum(499,np.floor((times[times>=5]-5)*50+1e-8).astype(int))
    observed[frames]=1
    information=np.where(observed>0,-np.log(probability),-np.log1p(-probability))
    return dict(onsets=times,event_observed=observed,dynamic_probability=probability.astype('float32'),
        observation_information_content_nats=information.astype('float32'),
        phase=phase.astype('float32'),phase_variance=var.astype('float32'),desain_raw=raw.astype('float32'),
        attribution_left=left,attribution_right=right,attribution_weight=weights.astype('float32'),
        attribution_residual=residual.astype('float32'),cwt_periods=profile['periods'].astype('float32'),
        cwt_weighted_presence=profile['weighted_presence'].astype('float32'),
        cwt_selected=profile['selected'],seed_period=np.asarray(profile['seed_period']),
        integration_clamps=np.asarray(clamps),integration_hz=np.asarray(1000),label_version=np.asarray(VERSION))
