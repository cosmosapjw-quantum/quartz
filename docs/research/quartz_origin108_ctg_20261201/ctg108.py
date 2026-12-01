"""Reference-only controller before cost-to-go implementation."""
def predict(rows,config,context,price,local=False):
    return dict(skip=False,mean=0.,support=0,score=0.)
def mask(rows,config,progress,price):
    return 15
