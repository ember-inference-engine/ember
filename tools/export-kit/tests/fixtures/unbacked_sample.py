def traced(x):
    x.handle = -1
    if x.handle:
        pass
    if x.handle >= 0:
        pass


@custom_op
def opaque(x):
    if x.handle:
        pass
