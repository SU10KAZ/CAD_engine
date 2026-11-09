"""Length covered by native stroke buffers, without buffering a global union."""
from shapely.ops import unary_union

def coverage(boundary,tree,lines,tolerance,cache):
    pieces=[]
    for value in tree.query(boundary,predicate='dwithin',distance=tolerance):
        index=int(value)
        if index not in cache:cache[index]=lines[index].buffer(tolerance)
        cut=boundary.intersection(cache[index])
        if not cut.is_empty:pieces.append(cut)
    return unary_union(pieces).length/max(boundary.length,1e-15)
