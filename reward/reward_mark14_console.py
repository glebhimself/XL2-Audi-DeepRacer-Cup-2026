import numpy as e
R, Q, T, A, Y, n3, n4, n5, W, S, P, i, o, Z, X, _ = min, range, e.clip, e.linalg.norm, e.roll, e.array, e.column_stack, e.arctan2, e.maximum, e.minimum, e.arange, max, abs, e.pi, 2.8, 150


def h(a):
	a = T(a, 0, 1)
	return a*a*(3-2*a)


def d(b):
	return sum(Y(b, a, 0)*(4-o(a))for a in Q(-3, 4))/16


def j(a):
	return (a+Z) % (2*Z)-Z


def g(a):
	a = e.asarray(a, float)
	a = a[A(Y(a, -1, 0)-a, axis=1) > 1e-6]
	c = Y(a, -1, 0)-a
	d = A(c, axis=1)
	b = e.r_[0, d.cumsum()]
	return (a, c, d, b), b[-1]


def f(m, n, p):
	k, b, f, j = m
	g = n3([n, p])-k
	c = T(e.sum(g*b, 1)/f**2, 0, 1)
	d = g-b*c[:, None]
	h = e.sum(d**2, 1)
	a = int(e.argmin(h))
	return h[a], j[a]+c[a]*f[a], (b[a, 0]*d[a, 1]-b[a, 1]*d[a, 0])/f[a], a, c[a]


class a:
	def __init__(b, U, V, L=6):
		b.q, b.z = g(U)
		if len(b.q[0]) < 3 or b.z < 2:
			raise ValueError()
		b.h = i(24, int(b.z/.1)+1)
		b.p = b.z/b.h
		C = P(b.h)*b.p
		f = n4([e.interp(C, b.q[3], e.r_[b.q[0][:, D], b.q[0][0, D]])for D in (0, 1)])
		m = Y(f, -2, 0)-Y(f, 2, 0)
		J = b.f = n5(m[:, 1], m[:, 0])
		K, M = f-Y(f, 6, 0), Y(f, -6, 0)-f
		k = n5(M[:, 1], M[:, 0])-n5(K[:, 1], K[:, 0])
		b.k = j(k)/(6*b.p)
		c = e.where(o(b.k) < .18, 0, e.sign(b.k))
		for p in Q(b.h):
			if c[p] == 0 and c[p-1] == c[(p+1) % b.h]:
				c[p] = c[p-1]
		B = list(e.flatnonzero(c != Y(c, 1))) or [0]
		b.g = []
		v = e.zeros(b.h)
		for r, s in zip(B, B[1:]+[B[0]+b.h]):
			t = P(r, s) % b.h
			x = sum(o(b.k[t]))*b.p
			if not c[r] or x < Z/12:
				continue
			A = len(t)*b.p
			b.g.append((r*b.p, A, .6*A, c[r], x))
			z = P(len(t))*b.p/A
			v7 = e.where(z < .6, z/.6, (1-z)/.4)
			v[t] = c[r]*V/L*h(x/1.2)*h(v7)
		v = d(v)
		b.A = d(f+v[:, None]*n4((-e.sin(J), e.cos(J))))
		b.B, v3 = g(b.A)
		m = Y(b.A, -2, 0)-Y(b.A, 2, 0)
		b.w = n5(m[:, 1], m[:, 0])
		k = Y(b.w, -3)-Y(b.w, 3)
		k = o(j(k))/(6*b.p)
		u = T(e.sqrt(3.84/W(d(k), 1e-6)), 1.2, 2.8)
		b.K = u
		for q in Q(41):
			n = Y(u, -q)
			b.K = S(b.K, W(n, e.sqrt(n**2+3.24+12*q*b.p)-1.8))
		if L == 6:
			E = a(U, V, 4)
			b.K = S(b.K, E.K)
		F = [0, b.z]
		for R, y in enumerate(b.g):
			w = b.g[R-1]
			s = w[0]+w[1]
			H = (y[0]-s) % b.z
			if H <= .35 and i(y[4], w[4]) <= 100*Z/180 and y[3] != w[3]:
				continue
			F.append((s+H/2) % b.z)
		b.b = sorted(set(F))
		N = [sum(b.p/b.K[(C >= c) & (C < a)])for c, a in zip(b.b, b.b[1:])]
		b.R = n3(N)/sum(N)
		v5 = h((.1-o(b.k))/.05)
		G = u+v5*(X-u)
		b.s = G.copy()
		for q in Q(41):
			n = Y(G, -q)
			b.s = S(b.s, W(n, e.sqrt(n**2+3.24+12*q*b.p)-1.8))
		b.s = W(b.K, b.s)
		if L == 6:
			b.s = S(b.s, E.s)

	def P(a, h, k):
		e, e, g, b, c = f(a.B, h, k)
		d = (b+1) % a.h
		return g, a.w[b]+c*j(a.w[d]-a.w[b]), a.K[b]+c*(a.K[d]-a.K[b])

	def N(a, g, h):
		c, c, c, b, d = f(a.B, g, h)
		e = (b+1) % a.h
		return a.s[b]+d*(a.s[e]-a.s[b])

	def v(a, n):
		d = n % a.z/a.p
		b, g = int(d) % a.h, d-int(d)
		f = o(a.k[P(b-2, b+10) % a.h])
		k, c = h((.1-i(f[:-1]))/.05), a.w[(b+4) % a.h]
		c += h(g)*j(a.w[(b+5) % a.h]-c)
		return (k+g*(h((.1-i(f[1:]))/.05)-k))*h((R(((m[0]-n) % a.z for m in a.g), default=a.z)-1.5)/1.5), c


class b:
	def __init__(a):
		a.u = a.Q = None
		a.J()

	def J(a):
		a.y = a.d = a.c = a.F = None
		a.n = a.t = a.e = a.a = a.C = a.m = a.D = 0
		a.j = e.zeros(len(a.u.R))if a.u else []
		a.M = e.zeros((len(a.j), 2))

	def G(a):
		a.n = 1
		a.d = a.c = a.F = None
		return .001

	def E(a, b):
		if a.n:
			return 0
		d, h = a.M.T
		c = S(d/e.diff(a.u.b), 1-a.j)
		f = a.u.R*c*h/W(d, 1e-9)
		g = sum(20*f[b])
		a.j[b] += c[b]
		a.M[b] = 0
		return g

	def H(b, c, a):
		b.d, b.c = c, a
		return a

	def r(b, ad):
		try:
			s, t, y, g, k, n, z, u, w = [float(ad[a])for a in ('x', 'y', 'heading', 'progress', 'steps', 'track_width', 'distance_from_center', 'speed', 'steering_angle')]
			H, B = tuple(map(tuple, ad['waypoints'])), ad['all_wheels_on_track']
			if not e.isfinite(s+t+y+g+k+n+z+u+w+sum(sum(a)for a in H)) or not (0 <= k == int(k) and 0 <= g <= 100.000001 and .1 <= n <= 5 and 0 <= u <= 6 and 0 <= z <= 10 and i(o(s), o(t)) <= 100 and o(w) <= 90 and isinstance(B, bool)):
				return b.G()
			if b.Q != H:
				b.u = a(H, n)
				b.Q = H
				b.J()
		except Exception:
			return b.G()
		F = s, t, y, g, k, n, z, u, w, B
		if b.d == F:
			return b.c
		ae = b.t and g < 10
		if b.y and (k < b.y[0] or ae or k <= 2 and k == b.y[0] and b.n and B):
			b.J()
		c = b.u
		v2, v, v1, v2, v2 = f(c.q, s, t)
		v %= c.z
		r, y = n/2-o(v1), y*Z/180
		m, b.y = b.y, (k, g, s, t, v, u)
		if m is None:
			b.L = b.x = g
			b.n = not (k <= 2 or ae) or g > 10
			D = .001
			if not B and r < -.12 and n/2-z < -.12:
				D = b.G()
			return b.H(F, D)
		q, C, N = (v-m[4]+c.z/2) % c.z-c.z/2, e.hypot(s-m[2], t-m[3]), i(0, g-b.x)*c.z/100
		b.x = i(b.x, g)
		am = k != m[0]+1 or g < m[1]-3 or i(C, o(q), N) > 2.5 or o(q-(g-m[1])*c.z/100) > .5+C or q < -.1 and o(j(y-c.f[int(v/c.p) % c.h])) >= Z/2 or not B and r < -.12 and n/2-z < -.12
		if am:
			return b.H(F, b.G())
		p = R(N, i(0, q), C)
		b.e += R(N, i(0, q))
		b.a += R(C, i(0, q))
		aa, G, x = c.P(s, t)
		d, ah = c.v(v)
		v8 = x
		x += d*i(0, (c.N(s, t)if d > 0 else v8)-v8)
		v6 = i(0, o(aa)-.1)
		G += d*j(ah-G)
		G += T(n5(-e.copysign(v6, aa), .8), -Z/9, Z/9)
		M = j(y-G)
		J, P = o(M*180/Z), .65+.35*e.exp(-.5*(v6/(.35*n/2))**2)
		P += d*(1-P)
		Y, V = h(i(0, c.k[int(v/c.p) % c.h]*v1)/.018), h(i(0, r)/R(.17, .45*n/2))
		L = .25+.75*V
		L += Y*(.5+.5*V-L)
		Q, U = (.2+.3*d+(.8-.3*d)*e.exp(-.5*(M/((30-20*d)*Z/180))**2))*P*L*e.exp(-.5*(i(0, u-x-.15)/.25)**2), p*Y*h((.12-r)/.16)
		b.m += U
		ac = 0
		if b.F and R(r, b.F[3]) >= .17:
			ac = .8*p*R(d, b.F[2])*h((10-J)/5)*h((10-o(b.F[1]*180/Z))/5)*h((o(w-b.F[0])-3)/12)
		b.F = w, M, d, r
		b.C += p/i(.1, R(m[5], x, X))
		b.D += p/i(x, .1)
		K, E = m[4], m[4]+i(0, q)
		ag, A = n3(c.b[:-1]), n3(c.b[1:])
		b.M += ((W(0, S(E, A)-W(K, ag))+W(0, S(E-c.z, A)-W(K-c.z, ag)))/i(q, 1e-9))[:, None]*n3([p, p*Q])
		af = b.E((K < A) & (E >= A) | (E-c.z >= A))
		v4 = v0 = 0
		if g >= 100 and not b.t:
			b.t = 1
			af += b.E(e.ones(len(b.j), bool))
			if not b.n and b.e >= .87*c.z and b.a >= .72*c.z:
				ab = 1-b.L/100
				v4, v0 = 70*ab, _*ab*T(3-2*b.C/i(b.D, 1e-9), 0, 1)*e.exp(-.15*b.m)
		D = i(.001, (8-3*d)*p*Q+(8+2*d)*p*Q*(h((30-J)/20)*h((r-.04)/.12))*R(R(u, X)/x, 1)**2*(1-.15*d*h((o(w)-3)/7)*h((5-J)/5)*h((r-.17)/.06))-6*U-ac)+af+v4+v0
		return b.H(F, D)


c = b()


def reward_function(a):
	return float(c.r(a))
