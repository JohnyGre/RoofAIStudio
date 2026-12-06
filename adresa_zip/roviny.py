"""Rekonštrukcia obálky z podopretých priesečníc a spoločného meraného obrysu."""
from itertools import combinations
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import label
from shapely import concave_hull,contains_xy
from shapely.geometry import MultiPoint,LineString,Polygon,Point,box
from shapely.ops import polygonize,unary_union
from sklearn.linear_model import RANSACRegressor
from shapely.geometry.polygon import orient


def parts(geom):
    return [p for p in getattr(geom,"geoms",[geom]) if p.geom_type=="Polygon" and p.area>.8]


def outline(p):
    g=concave_hull(MultiPoint(p[:,:2]),ratio=.085,allow_holes=False)
    return g.buffer(.25,join_style=2).buffer(-.15,join_style=2).simplify(.52,preserve_topology=True)


def dense_components(p,cell=.65):
    ij=np.floor((p[:,:2]-p[:,:2].min(axis=0))/cell).astype(int)
    grid=np.zeros(ij.max(axis=0)+1,bool);grid[tuple(ij.T)]=True
    lab,n=label(grid,np.ones((3,3)));ids=lab[tuple(ij.T)]
    return [p[ids==k] for k in range(1,n+1) if (ids==k).sum()>=55]


def segment(points):
    remaining=points;records=[]
    for iteration in range(24):
        if len(remaining)<65:break
        fit=RANSACRegressor(residual_threshold=.09,max_trials=900,random_state=10).fit(remaining[:,:2],remaining[:,2])
        mask=fit.inlier_mask_
        if mask.sum()<65:break
        chunks=dense_components(remaining[mask]);remaining=remaining[~mask]
        for p in chunks:
            design=np.c_[p[:,:2],np.ones(len(p))]
            coef=np.linalg.lstsq(design,p[:,2],rcond=None)[0]
            if np.linalg.norm(coef[:2])>3 or outline(p).area<2:continue
            records.append((p,coef))
    kept=[]
    for pts,coef in records:
        # Two returns on a thin roof can form parallel layers. Keep the better
        # sampled upper surface where the lower patch covers the same area.
        xy=pts[:,:2]
        shadow=False
        for other,fit in kept:
            dz=xy@(fit[:2]-coef[:2])+fit[2]-coef[2]
            near=cKDTree(other[:,:2]).query(xy)[0]<.7
            if np.mean(near & (dz>0) & (dz<.65))>.82:
                shadow=True;break
        if not shadow:kept.append((pts,coef))
    return kept


def reconstruct(points):
    records=segment(points)
    if not records:return []
    slopes=[np.linalg.norm(c[:2]) for _,c in records]
    layers=[[i for i,s in enumerate(slopes) if s>=.08]]
    layers.extend([[i] for i,s in enumerate(slopes) if s<.08])
    results=[]
    for ids in filter(bool,layers):
        cloud=np.vstack([records[i][0] for i in ids])
        for patch in dense_components(cloud):
            for border in parts(outline(patch)):
                relevant=[];samples=[];labels=[]
                for i in ids:
                    p=records[i][0];buffer=border.buffer(.4);near=p[contains_xy(buffer,p[:,0],p[:,1])]
                    if len(near)<25:continue
                    relevant.append(i);samples.extend(near[:,:2]);labels.extend([i]*len(near))
                if not relevant:continue
                samples=np.array(samples);labels=np.array(labels);tree=cKDTree(samples)
                lines=[border.boundary];bounds=border.bounds
                center=np.array(border.centroid.coords[0]);radius=2*np.hypot(bounds[2]-bounds[0],bounds[3]-bounds[1])
                # Test for a common eave in a hipped roof. Require slopes facing
                # around the building and similar measured lower contours.
                coefs=[records[i][1] for i in relevant]
                angles=sorted(np.arctan2(c[1],c[0])%(2*np.pi) for c in coefs)
                levels=[np.percentile(samples[labels==i]@c[:2]+c[2],2) for i,c in zip(relevant,coefs)]
                common=(len(relevant)>=3 and max(np.diff(angles+[angles[0]+2*np.pi]))<np.deg2rad(155)
                        and np.ptp(levels)<.32 and min(slopes[i] for i in relevant)>.12)
                height=float(np.median(levels))
                if common:
                    border=border.buffer(.85,join_style=2)
                    lines=[border.boundary]
                    for coef in coefs:
                        n=coef[:2];mid=center-n*(center@n+coef[2]-height)/(n@n)
                        direction=np.array([-n[1],n[0]])/np.linalg.norm(n)
                        lines.append(LineString([mid-radius*direction,mid+radius*direction]))
                elif len(relevant)==1 and slopes[relevant[0]]<.08:
                    rectangle=border.minimum_rotated_rectangle
                    if layers[0]:
                        ref=records[layers[0][0]][1][:2];u=ref/np.linalg.norm(ref)
                        basis=np.column_stack((u,[-u[1],u[0]]))
                        dense=cKDTree(samples).query_ball_point(samples,.58,return_length=True)>=7
                        if dense.sum()>=55:
                            xy=samples[dense]@basis
                            lo,hi=np.percentile(xy,[1,99],axis=0)
                            rect=Polygon(np.array(box(*(lo-.10),*(hi+.10)).exterior.coords)@basis.T)
                            # A rectangular outline is justified only for a nearly filled patch.
                            if .78*border.area<rect.area<1.2*border.area and np.mean(contains_xy(rect,samples[:,0],samples[:,1]))>.85:
                                rectangle=rect
                    if rectangle.area<1.35*border.area:
                        border=rectangle;lines=[border.boundary]
                for i,j in combinations(relevant,2):
                    a,b,c=records[i][1]-records[j][1];n=np.array([a,b]);norm=np.linalg.norm(n)
                    if norm<.01:continue
                    near=[]
                    for k in (i,j):
                        xy=samples[labels==k];near.append(xy[np.abs(xy@n+c)/norm<.7])
                    if min(map(len,near))<4:continue
                    if (cKDTree(near[0]).query(near[1])[0]<1.25).sum()<3:continue
                    mid=center-n*(center@n+c)/norm**2;direction=np.array([-b,a])/norm
                    line=LineString([mid-radius*direction,mid+radius*direction])
                    lines.append(line)
                groups={i:[] for i in relevant}
                for cell in polygonize(unary_union(lines)):
                    if not border.covers(cell.representative_point()):continue
                    mask=contains_xy(cell,samples[:,0],samples[:,1])
                    votes=labels[mask]
                    if len(votes)<3:
                        _,indexes=tree.query(cell.representative_point().coords[0],k=min(7,len(samples)));votes=labels[np.atleast_1d(indexes)]
                    owner=Counter(votes.tolist()).most_common(1)[0][0]
                    xy=np.array(cell.representative_point().coords[0]);coef=records[owner][1]
                    if not common or xy@coef[:2]+coef[2]>=height:groups[owner].append(cell)
                for i,cells in groups.items():
                    for poly in parts(unary_union(cells)):
                        # Ignore sub-sampling voids along plane intersections.
                        holes=[r for r in poly.interiors if Polygon(r).area>1.0]
                        poly=Polygon(poly.exterior,holes)
                        if poly.interiors: # split holes into simple faces for Wavefront
                            from shapely import constrained_delaunay_triangles
                            faces=parts_no_filter(constrained_delaunay_triangles(poly))
                        else:faces=[poly]
                        for face in faces:
                            ring=np.asarray(orient(face.simplify(.015),1).exterior.coords[:-1])
                            coef=records[i][1];v=np.c_[ring,ring@coef[:2]+coef[2]]
                            results.append(dict(vertices_3d=v,points=records[i][0],slope_deg=np.degrees(np.arctan(slopes[i])),coef=coef,edges=[]))
    return join_corners(results)


def join_corners(faces):
    from scipy.cluster.hierarchy import fclusterdata
    flat=[(j,k,v) for j,f in enumerate(faces) for k,v in enumerate(f["vertices_3d"])]
    if not flat:return []
    xyz=np.asarray([v for j,k,v in flat])
    clusters=fclusterdata(xyz,.48,criterion="distance",method="complete")
    updated=[f["vertices_3d"].copy() for f in faces]
    for group in np.unique(clusters):
        ix=np.flatnonzero(clusters==group)
        if len(ix)<2:continue
        owners={flat[i][0] for i in ix}
        if any(faces[j]["slope_deg"]<4.6 for j in owners) and len(owners)>1:continue
        mid=xyz[ix].mean(axis=0)
        cf=np.array([faces[j]["coef"] for j in owners])
        if len(cf)>=3:
            system=np.c_[cf[:,:2],-np.ones(len(cf))]
            vertex,_,rank,_=np.linalg.lstsq(system,-cf[:,2],rcond=None)
            if rank==3 and np.linalg.norm(mid-vertex)<.45:mid=vertex
        for i in ix:
            j,k,_=flat[i];updated[j][k]=mid
    output=[]
    for f,v in zip(faces,updated):
        ring=list(v[np.linalg.norm(v-np.roll(v,1,axis=0),axis=1)>.015])
        while len(ring)>3:
            for k in range(len(ring)):
                a,b=ring[k-1],ring[(k+1)%len(ring)];d=b-a
                if np.linalg.norm(d)<.01:continue
                t=(ring[k]-a)@d/(d@d)
                if 0<t<1 and np.linalg.norm(ring[k]-a-t*d)<.065:
                    ring.pop(k);break
            else:break
        if len(ring)>=3:
            f["vertices_3d"]=np.asarray(ring);output.append(f)
    return output


def parts_no_filter(geom):
    return [p for p in geom.geoms if p.geom_type=="Polygon" and p.area>0]
