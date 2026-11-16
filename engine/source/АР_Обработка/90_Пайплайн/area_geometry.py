"""Area-only view of source geometry for wall and fill analysis.

Clipping a fill by a PDF clip path or the view crop, or subtracting one material
from another, may leave zero-area pieces (a LineString along a shared edge, a
Point at a touching corner) beside the polygon in a GeometryCollection. Shapely 2
returns None for the boundary of any GeometryCollection, empty ones included, so
such a region cannot be measured. These helpers keep the polygonal part exactly
as computed (no buffer, snap or repair) and report every dropped piece, so the
caller records it in QA instead of failing the sheet or hiding it.
"""
from shapely.geometry import MultiPolygon, Polygon
from shapely import get_parts


def area_part(geometry):
    """(Polygon | MultiPolygon, dropped): the area of `geometry` and its non-areal pieces.

    `dropped` lists {'geom_type', 'length_pdf_pt'} for each LineString, Point or
    other zero-area piece that was not kept. An empty or wholly degenerate input
    gives Polygon() (empty area, valid boundary); the caller decides what an empty
    area means and records it.
    """
    if geometry is None:
        raise ValueError('Source geometry is missing')
    if geometry.geom_type in ('Polygon', 'MultiPolygon'):
        return (geometry if not geometry.is_empty else Polygon()), []
    polygons, dropped = [], []
    for part in get_parts(geometry):
        if part.is_empty:
            continue
        if part.geom_type == 'Polygon':
            polygons.append(part)
        elif part.geom_type == 'MultiPolygon':
            polygons.extend(get_parts(part))
        else:
            dropped.append({'geom_type': part.geom_type, 'length_pdf_pt': part.length})
    if not polygons:
        return Polygon(), dropped
    if len(polygons) == 1:
        return polygons[0], dropped
    return MultiPolygon(polygons), dropped


def area_boundary(geometry):
    """Boundary of the area of `geometry`; never None (empty area → empty MultiLineString)."""
    area, _ = area_part(geometry)
    return area.boundary
