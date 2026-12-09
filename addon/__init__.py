"""AdaptCDT: UV-space adaptive CDT displacement remesher and native LOD system."""
bl_info = {
    "name": "AdaptCDT",
    "author": "AlexanderTheGreet",
    "version": (0, 3, 0),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar > AdaptCDT",
    "description": "Adaptive UV-space CDT displacement remesher with native Geometry Nodes LOD",
    "category": "Mesh",
}

from . import operators, props


def register():
    props.register()
    operators.register()


def unregister():
    operators.unregister()
    props.unregister()
