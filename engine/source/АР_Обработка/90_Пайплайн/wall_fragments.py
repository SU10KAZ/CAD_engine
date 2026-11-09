"""Short source wall remainders retain their original underlay and host contact."""
import math
from shapely.geometry import shape


def supported_remainder(original,region,concrete,scale,area,effective,lines,density,boundary_fraction,external_boundary_fraction=None):
    support=boundary_fraction if external_boundary_fraction is None else external_boundary_fraction
    if original.geom_type!='Polygon'or area<3000 or effective<15 or len(lines)<2 or density<.002 or support<.9:return None
    if boundary_fraction<.25:return None
    rect=original.minimum_rotated_rectangle
    if rect.area<=0 or original.area/rect.area<.98:return None
    pts=list(rect.exterior.coords);sides=[math.dist(a,b)*scale for a,b in zip(pts,pts[1:])]
    short,long=min(sides),max(sides)
    if long<350 or min(abs(short-v)for v in(80,100,200))>5:return None
    if region.boundary.intersection(concrete.buffer(.2/scale)).length*scale<20:return None
    if original.intersection(concrete).area<=.5/(scale*scale):return None
    return {'template_id':'source-wall-remainder-v1','original_underlay_short_side_mm':short,
        'original_underlay_length_mm':long,'source_monolith_contact':True,'external_source_boundary_support_fraction':support,
        'geometry_source':'source_hatched_wall_underlay_remainder_at_monolith_contact'}
