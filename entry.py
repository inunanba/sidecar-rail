"""Sidecar Rail: connected demand corridors around a cycle-and-chord backbone.
Only the two named CLI files are read/written; no outside data or random state.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import json
import sys
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

R = .9994  # conservative tube width; the official samples at most .05 km apart
EPS = 1.e-8
def sq(a): return np.einsum('...i,...i->...', a, a)
def project(x,a,b):
    ab=b-a
    t=np.clip(np.einsum('...i,...i->...', x-a, ab)/np.maximum(sq(ab),1e-18),0.,1.)
    return a+t[...,None]*ab
def near(x,a,b):
    return sq(x-project(x,a,b)) <= R*R
def cross(a,b): return a[...,0]*b[...,1] - a[...,1]*b[...,0]
def corridors(x,a,b):
    # Compact, in-memory cell lookup for alternative backbone corridors.
    kd=cKDTree(x);d=np.sqrt(sq(b-a));mid=(a+b)/2;ind=[];sizes=[]
    for h in range(0,len(a),192):
        zz=kd.query_ball_point(mid[h:h+192],d[h:h+192]*.5+1.001,return_sorted=True)
        k=np.array(list(map(len,zz)));rr=np.repeat(np.arange(len(zz)),k)
        sel=np.concatenate(zz).astype(np.int32)
        ok=near(x[sel],a[h+rr],b[h+rr]);ind.append(sel[ok]);sizes.extend(np.bincount(rr[ok],minlength=len(zz)))
    indices=np.concatenate(ind);return csr_matrix((np.ones(len(indices),np.float32),indices,np.r_[0,np.cumsum(sizes)].astype(np.int32)),shape=(len(a),len(x)))

def skeleton(nodes,w,x):
    from scipy.sparse.csgraph import minimum_spanning_tree
    import networkx as nx
    peaks=np.array(nodes); n=len(peaks)
    ds=cdist(peaks,peaks)
    if len(x) and w.sum()>0:
        pu,pv=np.triu_indices(n,k=1);M=corridors(x,peaks[pu],peaks[pv])
        # Longer links should not crowd out the shorter local connections needed for a useful network.
        service=np.asarray(M@np.asarray(w,np.float32)).ravel()/np.maximum(.25,ds[pu,pv])
        unit=max(np.median(service),w.sum()/3000.,1.)
        weights=ds.copy(); weights[pu,pv]*=(1.15-.28*np.minimum(1.8,service/unit));weights[pv,pu]=weights[pu,pv]
    else:weights=ds
    mst=minimum_spanning_tree(weights).tocoo()
    skeleton=[(int(a),int(b)) for a,b in zip(mst.row,mst.col)]
    if n<3:
        u,v=skeleton[0];a,b=peaks[u],peaks[v];delta=b-a;norm=np.linalg.norm(delta)
        mid=np.clip((a+b)/2+np.array([-delta[1],delta[0]])/norm*.45,-30.45,30.45)
        if np.linalg.norm(mid-(a+b)/2)<.01:mid=(a+b)/2-np.array([-delta[1],delta[0]])/norm*.30
        nodes.append(mid.tolist());return [(u,v),(u,2),(v,2)]
    # Split acute forks at their Fermat junction; branches are allowed to join
    # between population peaks rather than paying for parallel approach tracks.
    for rep in range(n):
        neigh={i:[] for i in range(len(nodes))}
        for a,b in skeleton:neigh[a].append(b);neigh[b].append(a)
        nn=np.array(nodes); best=.10; choice=None
        for a,A in neigh.items():
            if len(A)<2: continue
            for qi,b in enumerate(A):
                for c in A[qi+1:]:
                    tri=nn[[a,b,c]]; lengths=np.linalg.norm(tri-np.roll(tri,1,axis=0),axis=1)
                    if min(lengths)<.3:continue
                    q=tri.mean(axis=0)
                    for it in range(12):
                        inv=1/np.maximum(np.linalg.norm(tri-q,axis=1),1.e-6);q=np.average(tri,axis=0,weights=inv)
                    parts=np.linalg.norm(tri-q,axis=1)
                    if min(parts)<.18:continue
                    gain=lengths[0]+lengths[1]-parts.sum()
                    if gain>best:best=gain;choice=(a,b,c,q)
        if not choice:break
        a,b,c,q=choice;idx=len(nodes);nodes.append(q.tolist())
        skeleton=[(i,j) for i,j in skeleton if {i,j} not in ({a,b},{a,c})]
        skeleton.extend([(i,idx) for i in (a,b,c)])
    # Subdivide long track, so a low-cost crossover can start at a real junction.
    seg=[]
    for a,b in skeleton:
        A=np.array(nodes[a]);B=np.array(nodes[b]);k=max(1,int(np.ceil(np.linalg.norm(A-B)/5.5)));last=a
        for j in range(1,k):
            nn=len(nodes);nodes.append((A+(B-A)*j/k).tolist());seg.append((last,nn));last=nn
        seg.append((last,b))
    edges=set(tuple(sorted(z)) for z in seg); nn=np.asarray(nodes);N=len(nn); d=cdist(nn,nn)
    around=np.array([w[ids].sum() for ids in cKDTree(x).query_ball_point(peaks,2.)]) if len(x) else np.zeros(n)
    sparse=float((around<15000.).mean())
    cap=.012+.37*sparse
    pair,other=np.triu_indices(n,k=1);dc=ds[pair,other]
    ids1,ids2=np.triu_indices(N,k=1)
    routecells=corridors(x,nn[ids1],nn[ids2]) if len(x) else None
    pending=np.ones(len(x),bool);pairid=np.zeros((N,N),int);pairid[ids1,ids2]=pairid[ids2,ids1]=np.arange(len(ids1))
    if routecells is not None:
        for i,j in edges:
            z=pairid[i,j];pending[routecells.indices[routecells.indptr[z]:routecells.indptr[z+1]]]=False
    for rep in range(2*N):
        raw=np.zeros((N,N));ne=np.asarray(sorted(edges));i,j=ne.T;raw[i,j]=raw[j,i]=d[i,j]
        paths=shortest_path(raw,directed=False)
        stretch=paths[pair,other]/dc
        G=nx.Graph();G.add_edges_from(edges);br=list(nx.bridges(G));G.remove_edges_from(br)
        mark=np.zeros((len(br),N),bool);klen=[]
        if br:
            P={u:i for i,c in enumerate(nx.connected_components(G)) for u in c};tree=nx.Graph();tree.add_edges_from((P[a],P[b]) for a,b in br)
            for k,(a,b) in enumerate(br):
                u,v=P[a],P[b];tree.remove_edge(u,v);comp=nx.node_connected_component(tree,u);tree.add_edge(u,v)
                mark[k]=[P[t] in comp for t in range(N)];klen.append(d[a,b] if 0<mark[k,:n].sum()<n else 0.)
        klen=np.asarray(klen);line=d[i,j].sum();cut=klen.sum()
        excess=max(0.,cut/line-cap)
        ratio=stretch.mean()
        if excess<=0 and ratio<=1.341 and np.quantile(stretch,.90)<=1.78:break
        keep=paths[ids1,ids2]>d[ids1,ids2]*1.018
        a,b=ids1[keep],ids2[keep];length=d[a,b]
        yieldkm=(routecells@(w*pending).astype(np.float32))[keep]/np.maximum(length,.01) if routecells is not None else np.zeros(len(a))
        discount=np.clip(yieldkm*(500./max(1.,w.sum())),0.,.66)
        if not len(a):break
        cuts=(np.sum((mark[:,a]!=mark[:,b])*klen[:,None],axis=0) if len(klen) else np.zeros(len(a)))
        route_weight=np.clip(stretch-1.,.12,1.2)
        best=-1.;win=None
        # Cheap bound selects worthwhile geometries before scoring all peak-pair distance gains.
        prior=(paths[a,b]-length)/np.maximum(length,.1)+.9*cuts/np.maximum(length,.1)
        order=np.argsort(-prior,kind='stable')[:max(280,min(950,len(a)))]
        for off in range(0,len(order),64):
            h=order[off:off+64]; aa=a[h];bb=b[h];lengths=length[h]
            new=np.minimum(paths[aa[:,None],pair]+paths[bb[:,None],other],paths[aa[:,None],other]+paths[bb[:,None],pair])+lengths[:,None]
            # saturate redundancy gain at the share still needing protection
            saved=np.minimum(cuts[h],max(0.,cut-cap*line))
            dg=np.sum(np.maximum(0.,paths[pair,other]-new)/dc*route_weight,axis=1)/len(pair)
            gain=(dg*line*(.65 if ratio<1.32 else 2.8) + saved*(.65 if ratio>1.37 else 1.0))/(np.maximum(.002,lengths)**.96*(1.-discount[h]))
            z=np.argmax(gain)
            if gain[z]>best:best=float(gain[z]);win=(int(aa[z]),int(bb[z]))
        if win is None or best<=1e-10:break
        edges.add(win)
        if routecells is not None:
            z=pairid[win];pending[routecells.indices[routecells.indptr[z]:routecells.indptr[z+1]]]=False
    return sorted(edges)

def make_candidates(x,w):
    # Lattice-independent candidate bank: use populated anchors and a uniform tile cap.
    # Native population row alignment is useful but diagonals are explicitly considered too.
    cells=np.floor((x+30)/1.10).astype(int);_,ii=np.unique(cells,axis=0,return_index=True)
    base=x[np.sort(ii)]
    mids=[]; deltas=[]
    for angle in (0,90,30,60,120,150):
        v=np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle))]);norm=np.array([-v[1],v[0]])
        shifts=(0.,.42) if angle in (0,90) else (0.,)
        for s in shifts:
            for ln in (3.2,6.5,11.0):
                m=base+s*norm;delta=v*ln*.5
                a=np.clip(m-delta,-30.45,30.45);b=np.clip(m+delta,-30.45,30.45)
                mids.append((a+b)/2);deltas.append((b-a)/2)
    m=np.vstack(mids);d=np.vstack(deltas);A=m-d;B=m+d;s=sq(B-A)**.5
    adj=[]; counts=[];kd=cKDTree(x)
    for h in range(0,len(m),512):
        sl=slice(h,h+512); nn=kd.query_ball_point(m[sl],s[sl]/2+1.001,return_sorted=True)
        sizes=np.fromiter((len(q) for q in nn),int,count=len(nn));ii=np.repeat(np.arange(len(nn)),sizes)
        jj=np.concatenate(nn).astype(np.int32)
        sel=near(x[jj],A[h+ii],B[h+ii]);ii=ii[sel];jj=jj[sel]
        counts.append(np.bincount(ii,minlength=len(nn)));adj.append(jj)
    ix=np.concatenate(adj);ptr=np.r_[0,np.cumsum(np.concatenate(counts))].astype(np.int32)
    mat=csr_matrix((np.ones(len(ix),dtype=np.float32),ix,ptr),shape=(len(m),len(x)))
    return A,B,s,mat
def nearest(a,b,s,t):
    """For one or many proposed links vs old segments, endpoints or true crossings."""
    x1=project(a,s,t); x2=project(b,s,t); y1=project(s,a,b);y2=project(t,a,b)
    r=b-a; z=t-s;den=cross(r,z);st=s-a; valid=np.abs(den)>1e-12
    den=np.where(valid,den,1.); h=cross(st,z)/den; k=cross(st,r)/den
    hit=valid&(h>=0)&(h<=1)&(k>=0)&(k<=1)
    vals=np.stack((sq(a-x1),sq(b-x2),sq(s-y1),sq(t-y2),np.where(hit,0.,1e90)),axis=0)
    return vals,(x1,x2,y1,y2,a+h[...,None]*r)
def append_corridor(nodes,edges,aa,bb):
    a=np.array([nodes[i] for i,j in edges]);b=np.array([nodes[j] for i,j in edges])
    vals,pp=nearest(aa,bb,a,b);kind,j=np.unravel_index(np.argmin(vals),vals.shape);i,k=edges[j]
    if kind==0:op,npnt=pp[0][j],aa
    elif kind==1:op,npnt=pp[1][j],bb
    elif kind==2:op,npnt=a[j],pp[2][j]
    elif kind==3:op,npnt=b[j],pp[3][j]
    else:op=npnt=pp[4][j]
    def vertex(p):
        # Canonicalise shared end points without artificially shrinking long links.
        delta=sq(np.asarray(nodes)-p);idx=np.argmin(delta)
        if delta[idx]<1.e-14:return int(idx)
        nodes.append(np.asarray(p).tolist());return len(nodes)-1
    def edge(i,k):
        if i!=k and (min(i,k),max(i,k)) not in edges:edges.append((min(i,k),max(i,k)))
    x=vertex(op)
    if x!=i and x!=k:edges.pop(j);edge(i,x);edge(x,k)
    y=vertex(npnt);p=vertex(aa);q=vertex(bb);edge(x,y);edge(p,y);edge(y,q)
    return [(op,npnt),(aa,bb)]
def refine(nodes,edges,npeak,x,w,scale,steps,split=False):
    """Small deterministic line-shape changes: trade occupied cells against extra km.
    Peaks never move. Multiplicity counters price only the population *uniquely* served.
    """
    if not len(x):return
    if split:
        ne=[]
        for i,j in edges:
            a=np.array(nodes[i]);b=np.array(nodes[j]);k=max(1,int(np.ceil(np.linalg.norm(b-a)/3.8)));last=i
            for u in range(1,k):
                idx=len(nodes);nodes.append((a+(b-a)*u/k).tolist());ne.append((min(last,idx),max(last,idx)));last=idx
            ne.append((min(last,j),max(last,j)))
        edges[:]=ne
    n=np.array(nodes,float);ad=[[] for _ in n];count=np.zeros(len(x),np.int16);ids=[];tree=cKDTree(x)
    for k,(u,v) in enumerate(edges):
        ad[u].append((v,k));ad[v].append((u,k))
        ii=np.flatnonzero(near(x,n[u],n[v]));ids.append(ii);count[ii]+=1
    phi=np.arange(16)*2*math.pi/16;compass=np.c_[np.cos(phi),np.sin(phi)]
    for tick,rad in enumerate(steps):
        for u in (range(npeak,len(n)) if tick%2==0 else range(len(n)-1,npeak-1,-1)):
            if not ad[u]:continue
            q=n[u];vs=[v for v,k in ad[u]];ks=[k for v,k in ad[u]];ne=n[vs]
            for k in ks:count[ids[k]]-=1
            # nearby endpoints are mobile, and clamped to the permitted service area
            cands=[q[None],q+rad*compass]
            centroid=np.mean(ne,axis=0);dc=centroid-q
            if np.linalg.norm(dc)>EPS:cands.append((q+dc*min(1.,rad/np.linalg.norm(dc)))[None])
            if len(vs)==2:cands.append(project(q,ne[0],ne[1])[None])
            Q=np.clip(np.vstack(cands),-30.45,30.45)
            maxstep=np.linalg.norm(Q-q,axis=1).max();mask_ids=[]
            for v in ne:
                rr=np.linalg.norm(q-v)/2+maxstep+1.02
                mask_ids.extend(tree.query_ball_point((v+q)/2,rr))
            ix=np.unique(mask_ids).astype(int);ix=ix[count[ix]==0]
            pts=x[ix];hit=np.zeros((len(Q),len(ix)),bool)
            for v in ne:hit|=near(pts[None,:,:],Q[:,None,:],v)
            delta=np.sqrt(sq(Q[:,None,:]-ne[None,:,:]));z=delta.sum(axis=1)-(hit@w[ix])*scale
            z[delta.min(axis=1)<.02]=np.inf; z[0]=delta[0].sum()-np.sum(w[ix][hit[0]])*scale
            z[0]-=1e-8;pick=np.argmin(z);n[u]=Q[pick]
            for v,k in ad[u]:
                if pick:ids[k]=np.flatnonzero(near(x,n[u],n[v]))
                count[ids[k]]+=1
    nodes[:]=n.tolist()

def trim(nodes,edges,npeak,x,w,target):
    """Shorten terminal feeder tracks only when population target stays met."""
    if not len(x):return
    m=np.asarray(nodes);counts=np.zeros(len(x),np.int16);adj=[[] for _ in nodes];idx=[]
    for k,(i,j) in enumerate(edges):
        adj[i].append((j,k));adj[j].append((i,k))
        ids=np.flatnonzero(near(x,m[i],m[j]));counts[ids]+=1;idx.append(ids)
    total=w[counts>0].sum();needed=target*w.sum();deleted=set()
    if total<needed:return
    for it in range(3):
        best=[]
        for i in range(npeak,len(m)):
            if len(adj[i])!=1:continue
            j,k=adj[i][0];ids=idx[k];own=ids[counts[ids]==1];loss=w[own].sum()
            length=np.linalg.norm(m[i]-m[j])
            best.append((loss/max(length,1e-9),i))
        for _,i in sorted(best):
            if len(adj[i])!=1:continue
            j,k=adj[i][0];ids=idx[k];own=ids[counts[ids]==1];budget=total-needed; vec=m[i]-m[j]
            if w[own].sum()<=budget+1.e-9 and len(edges)-len(deleted)>1:
                counts[ids]-=1; total-=w[own].sum(); deleted.add(k)
                adj[i]=[];adj[j]=[(p,q) for p,q in adj[j] if q!=k];continue
            # Bisection: covered set grows monotonically along the segment.
            lo,hi=0.,1.
            for _ in range(18):
                t=(lo+hi)/2
                if w[own[~near(x[own],m[j],m[j]+vec*t)]].sum()<=budget:hi=t
                else:lo=t
            if hi>.9999:continue
            hi=min(1.,hi+.0001);m[i]=m[j]+hi*vec
            counts[ids]-=1;ii=np.flatnonzero(near(x,m[i],m[j]));counts[ii]+=1;idx[k]=ii
            total=w[counts>0].sum()
    edges[:]=[z for i,z in enumerate(edges) if i not in deleted];nodes[:]=m.tolist()

def planarize(nodes,edges):
    """The judge requires explicit junctions: split every true line intersection."""
    xy=np.asarray(nodes);e=np.asarray(edges);a=xy[e[:,0]];b=xy[e[:,1]];r=b-a;cuts=[[(0.,int(u)),(1.,int(v))] for u,v in edges]
    known={tuple(np.round(p,8)):i for i,p in enumerate(xy)}
    for i in range(len(e)):
        j=np.arange(i+1,len(e));den=cross(r[i],r[j]);mask=np.abs(den)>1e-10;j=j[mask];den=den[mask]
        s=a[j]-a[i];h=cross(s,r[j])/den;k=cross(s,r[i])/den
        mask=(h>=-1e-10)&(h<=1+1e-10)&(k>=-1e-10)&(k<=1+1e-10)
        for z,t,v in zip(j[mask],h[mask],k[mask]):
            q=a[i]+t*r[i];key=tuple(np.round(q,8))
            if key not in known:known[key]=len(nodes);nodes.append(q.tolist())
            vtx=known[key];cuts[i].append((float(np.clip(t,0,1)),vtx));cuts[z].append((float(np.clip(v,0,1)),vtx))
    out=set()
    for points in cuts:
        ids=[u for _,u in sorted(points)]
        out.update(tuple(sorted((u,v))) for u,v in zip(ids,ids[1:]) if u!=v)
    edges[:]=sorted(out)
def infill(nodes,edges):
    # Close cheap near-misses: a short transfer can unlock removal of a long alternate leg.
    xy=np.asarray(nodes);es=np.asarray(edges);a=xy[es[:,0]];b=xy[es[:,1]]
    cand=[]
    for u,q in enumerate(xy):
        s=project(q,a,b);z=sq(s-q);good=np.flatnonzero((z>.008**2)&(z<2.2**2))
        for k in good:cand.append((float(np.sqrt(z[k])),u,int(k),s[k]))
    if not cand:return
    raw=np.zeros((len(xy),len(xy)));l,r=es.T;raw[l,r]=raw[r,l]=np.sqrt(sq(a-b));D=shortest_path(raw,directed=False)
    nadd=0
    for gap,u,k,p in sorted(cand,key=lambda w:(w[0],w[1],w[2])):
        l,r=es[k];dl=np.linalg.norm(xy[l]-p);dr=np.linalg.norm(xy[r]-p);cur=np.minimum(D[:,l]+dl,D[:,r]+dr)
        if cur[u]<max(3.5,gap*3.8):continue
        pair=np.minimum(D[:,u,None]+cur[None,:],cur[:,None]+D[u,None,:])+gap;D=np.minimum(D,pair)
        key=tuple(sorted((int(l),int(r))))
        if key not in edges:continue
        if dl<.001:v=l
        elif dr<.001:v=r
        else:
            v=len(nodes);nodes.append(p.tolist());edges.remove(key)
            edges.extend([tuple(sorted((int(l),v))),tuple(sorted((int(r),v)))])
        if u!=v and tuple(sorted((u,int(v)))) not in edges:
            edges.append(tuple(sorted((u,int(v)))));nadd+=1
        if nadd>40:break

def prune(nodes,edges,npeak,x,w,cap,pprice):
    """Take away a chain only if all peaks still connect and route/bridge safeguards hold."""
    from scipy.sparse.csgraph import dijkstra
    import networkx as nx
    xy=np.asarray(nodes);G=nx.Graph();G.add_nodes_from(range(len(xy)))
    for i,j in edges:G.add_edge(i,j)
    pair,other=np.triu_indices(npeak,k=1);straight=np.sqrt(sq(xy[pair]-xy[other]))
    if len(pair)==0:return
    xx=cKDTree(x);pops=np.array([w[z].sum() for z in xx.query_ball_point(xy[:npeak],2.)])
    urban=(pops[pair]>=np.median(pops))&(pops[other]>=np.median(pops))
    if not urban.any():urban=np.ones(len(pair),bool)
    def edge(i,j):return min(i,j),max(i,j)
    lens={edge(i,j):np.linalg.norm(xy[i]-xy[j]) for i,j in G.edges}; ids={e:np.flatnonzero(near(x,xy[e[0]],xy[e[1]])) for e in lens}
    counts=np.zeros(len(x),np.int16)
    for inds in ids.values():counts[inds]+=1
    def routing(graph,withcuts=False):
        a=np.array(list(graph.edges()));u,v=a.T
        s=np.sqrt(sq(xy[u]-xy[v]));m=csr_matrix((np.r_[s,s],(np.r_[u,v],np.r_[v,u])),shape=(len(xy),len(xy)))
        ds=dijkstra(m,indices=np.arange(npeak),directed=False)[:,:npeak];st=ds[pair,other]/straight
        if not withcuts:return st
        if not np.all(np.isfinite(st)):return np.inf
        be=list(nx.bridges(graph)); gg=graph.copy();gg.remove_edges_from(be)
        P={u:i for i,c in enumerate(nx.connected_components(gg)) for u in c}
        T=nx.Graph();T.add_nodes_from(P.values());T.add_edges_from((P[a],P[b],dict(w=lens[edge(a,b)])) for a,b in be)
        root=P[0];held={i:0 for i in T}
        for j in range(npeak):held[P[j]]+=1
        par={v:u for u,v in nx.bfs_edges(T,root)};val=0.
        for u in reversed(list(par)):
            if 0<held[u]<npeak:val+=T[par[u]][u]['w']
            held[par[u]]+=held[u]
        return val/s.sum()
    base=routing(G); mean_lim=max(1.346,base.mean()+.002);urban_lim=max(1.34,base[urban].mean()+.005)
    cut_lim=max(cap,routing(G,True)+.001)
    for z in range(85):
        marked=set();ways=[]
        for i in G:
            if i>=npeak and G.degree(i)==2:continue
            for j in sorted(G[i]):
                path=[edge(i,j)];p=i;q=j
                if path[0] in marked:continue
                while q>=npeak and G.degree(q)==2:
                    t=next(t for t in G[q] if t!=p);path.append(edge(q,t));p,q=q,t
                marked.update(path)
                # Keep efficient feeders; allow removal when other lines cover their riders.
                arr=np.concatenate([ids[e] for e in path]);cells,mult=np.unique(arr,return_counts=True)
                loss=w[cells[counts[cells]==mult]].sum();length=sum(lens[e] for e in path)
                gain=length-loss*pprice
                if gain>.03:ways.append((gain,tuple(path)))
        ok=False
        for gain,path in sorted(ways,key=lambda z:(-z[0],z[1])):
            G.remove_edges_from(path)
            component=nx.node_connected_component(G,0)
            if not all(i in component for i in range(npeak)) or any(i not in component and G.degree(i)>0 for i in G):
                G.add_edges_from(path);continue
            st=routing(G)
            if st.mean()<=mean_lim and st[urban].mean()<=urban_lim and np.quantile(st,.92)<max(1.83,np.quantile(base,.92)+.005) and routing(G,True)<=cut_lim:
                for e in path:counts[ids[e]]-=1
                ok=True;break
            G.add_edges_from(path)
        if not ok:break
    edges[:]=sorted(edge(i,j) for i,j in G.edges())

def grow(city):
    xw=np.asarray(city["people"],float).reshape(-1,3); x=xw[:,:2]; w=xw[:,2]
    pp=np.asarray(city["peaks"],float).reshape(-1,2)
    uniq={}; mapping=[];nodes=[]
    for p in pp:
        key=tuple(p)
        if key not in uniq:uniq[key]=len(nodes);nodes.append(list(p))
        mapping.append(uniq[key])
    if not nodes: nodes.append(x[np.argmax(w)].tolist() if len(x) else [0.,0.])
    if len(nodes)==1:
        v=np.array(nodes[0]);v[0]+= .5 if v[0]<29 else -.5;nodes.append(v.tolist())
    original=len(nodes); edges=skeleton(nodes,w,x)
    if len(x) and w.sum()>0:
        refine(nodes,edges,original,x,w,600./w.sum(),(.86,.54,.32,.18),split=True)
        planarize(nodes,edges); infill(nodes,edges); planarize(nodes,edges)
        loads=np.array([w[z].sum() for z in cKDTree(x).query_ball_point(np.array(nodes[:original]),2.)]);cap=.016+.39*np.mean(loads<15000.)
        prune(nodes,edges,original,x,w,cap,490./w.sum())
        un=np.ones(len(x),bool)
        for u,v in edges: un &= ~near(x,np.array(nodes[u]),np.array(nodes[v]))
        local_load=np.array([w[z].sum() for z in cKDTree(x).query_ball_point(x,2.)]); target=float(np.clip(min(.56+.28*np.average(1.-np.exp(-local_load/55000.),weights=w), (w[local_load>30000.].sum()/w.sum())+.03),.635,.779))
        if w[~un].sum()<target*w.sum():
            A,B,L,mat=make_candidates(x,w)
            polished=False
            for step in range(420):
                if w[~un].sum()>=target*w.sum():
                    if polished:break
                    # A route that was appropriate while demand was uncovered can
                    # become unnecessarily long after adjoining corridors are built.
                    refine(nodes,edges,original,x,w,850./w.sum(),(.76,.43,.22,.105))
                    planarize(nodes,edges);prune(nodes,edges,original,x,w,cap,850./w.sum())
                    un[:]=True
                    for i,j in edges:un &= ~near(x,np.asarray(nodes[i]),np.asarray(nodes[j]))
                    polished=True
                    if w[~un].sum()>=target*w.sum():break
                scores=mat@np.asarray(w*un,dtype=np.float32)
                pure=scores/np.maximum(L,.01); best=-1.; pick=-1
                if pure.max()<=0:break
                # Exact connection gap for top benefit/km designs. A zero-gap design
                # can start inside a previous segment; splits create a genuine junction.
                top=np.argsort(-pure,kind='stable')[:384]
                ee=np.asarray(edges);nn=np.asarray(nodes);old1=nn[ee[:,0]];old2=nn[ee[:,1]]
                for h in range(0,len(top),32):
                    ids=top[h:h+32]
                    if pure[ids[0]]<best:break
                    val,_=nearest(A[ids,None,:],B[ids,None,:],old1,old2)
                    gap=np.sqrt(np.min(val,axis=(0,2))); rank=scores[ids]/(L[ids]+gap)
                    j=np.argmax(rank)
                    if rank[j]>best:best=float(rank[j]);pick=int(ids[j])
                if pick<0:break
                extra=append_corridor(nodes,edges,A[pick],B[pick]);old=int(un.sum())
                for c,e in extra:un &= ~near(x,c,e)
                if un.sum()==old:break
        trim(nodes,edges,original,x,w,target)
    live=sorted(set(mapping)|{k for e in edges for k in e});lookup={k:i for i,k in enumerate(live)}
    return {"nodes":[nodes[i] for i in live],"links":[[lookup[a],lookup[b]] for a,b in edges],"peaks":[lookup[k] for k in mapping]}
if __name__=="__main__":
    with open(sys.argv[1]) as f: data=json.load(f)
    ans=grow(data)
    with open(sys.argv[2],'w') as f:json.dump(ans,f,separators=(',',':'),allow_nan=False)
