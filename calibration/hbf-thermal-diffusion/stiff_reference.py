"""Independent 70-decimal scaling-and-squaring exp(-tG/C) for the endpoint fixtures."""

from decimal import Decimal as D, localcontext


def multiply(left, right):
    columns = list(zip(*right))
    return [[sum(x*y for x, y in zip(row, col)) for col in columns] for row in left]


def far_heater(layers, capacity, vertical, sink, watts, time_ps):
    with localcontext() as ctx:
        ctx.prec = 70
        capacity, vertical, sink, watts = [D(str(x)) for x in (capacity, vertical, sink, watts)]
        # Assemble a positive edge heat balance in nodal coordinates. The
        # production code uses Jacobi modes and a different time integrator.
        dt = D(time_ps) / D(10**12)
        a = [[D(0) for _ in range(layers)] for _ in range(layers)]
        a[0][0] = -sink*dt/capacity
        for i in range(1, layers):
            b = vertical*dt/capacity
            a[i][i] -= b
            a[i-1][i-1] -= b
            a[i][i-1] += b
            a[i-1][i] += b
        norm = max(sum(abs(x) for x in row) for row in a)
        halvings = 0
        while norm > D('0.25'):
            halvings += 1
            norm /= 2
        a = [[x/(D(2)**halvings) for x in row] for row in a]
        identity = [[D(i == j) for i in range(layers)] for j in range(layers)]
        result = [row.copy() for row in identity]
        term = identity
        for k in range(1, 65):
            term = [[v/k for v in row] for row in multiply(term, a)]
            result = [[u+v for u,v in zip(r,s)] for r,s in zip(result, term)]
            if max(abs(v) for row in term for v in row) < D('1e-67'):
                break
        else:
            raise ValueError('matrix exponential failed to converge')
        for _ in range(halvings):
            result = multiply(result, result)
        steady = [watts*(1/sink + i/vertical) for i in range(layers)]
        return [float(v - sum(x*y for x,y in zip(row, steady))) for v, row in zip(steady, result)]
