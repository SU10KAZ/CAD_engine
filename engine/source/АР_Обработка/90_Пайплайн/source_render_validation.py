"""Local numeric comparison of vector material masks with the rendered PDF.

No image or PDF is transmitted. This check detects large unprinted material
areas, such as an unclipped paint rectangle covering otherwise white rooms.
It checks visible source agreement, not engineering material classification.
"""
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from shapely.geometry import shape
from shapely.ops import unary_union
import pipeline as p


def printed_monolith(data):
    """Union of the monolith that is printed as a grey fill. Monolith restored from the concrete hatch and the outline of
    a column under a wall are white in the render by nature: the first is left out, the second counts as its source fill."""
    return unary_union([shape(row.get('source_fill_geometry')or row['geometry'])for row in data['monolith']
                        if not row.get('restored_from_concrete_hatch')])


def monolith_mask_metrics(page,data,width=3200):
    crop=p.fitz.Rect(data['summary']['crop_pdf_display_pt']);factor=width/crop.width
    pix=page.get_pixmap(matrix=p.fitz.Matrix(factor,factor),clip=crop,colorspace=p.fitz.csRGB,alpha=False)
    rgb=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3)
    image=Image.new('L',(pix.width,pix.height));draw=ImageDraw.Draw(image)
    union=printed_monolith(data)
    def polygons(g):
        if g.geom_type=='Polygon':return[g]
        return[part for q in getattr(g,'geoms',[])for part in polygons(q)]
    def points(coords):return[((x-crop.x0)*factor,(y-crop.y0)*factor)for x,y in coords]
    for poly in polygons(union):
        draw.polygon(points(poly.exterior.coords),fill=255)
        for ring in poly.interiors:draw.polygon(points(ring.coords),fill=0)
    mask=np.asarray(image.filter(ImageFilter.MinFilter(3)))>0
    white=np.min(rgb,axis=2)>=245;gray=(np.min(rgb,axis=2)>=186)&(np.max(rgb,axis=2)<=199)
    total=int(mask.sum());white_inside=int((mask&white).sum());gray_total=int(gray.sum());gray_hit=int((gray&(np.asarray(image)>0)).sum())
    fraction=white_inside/max(total,1)
    return {'method':'local_pdf_render_against_source_vector_material_mask','image_transmitted':False,
        'render_width_px':pix.width,'render_height_px':pix.height,'interior_material_pixels':total,
        'source_white_pixels_inside_material':white_inside,'white_conflict_fraction':fraction,
        'visible_gray_source_pixels':gray_total,'visible_gray_pixels_covered':gray_hit,
        'visible_gray_source_coverage':gray_hit/max(gray_total,1),
        'large_unprinted_material_regions_detected':fraction>.15,
        'engineering_material_identity_verified':False,'quantity_release_allowed':False}
