"""Mark14: the reward behind our virtual-qualifying entry (Oct 2026), in readable form.

The console received the compact twin in reward_mark14_console.py, because the whole model request had to fit
into 8,192 bytes. Both versions scored 9,669 recorded steps identically.

How it works, in short:
- Geometry builds a reference line from the track waypoints: it eases inward in each corner (track width / 6)
  and computes target speeds from curvature, with a braking preview over the next metres.
- On straights a "free" weight relaxes the line and raises the target towards V_MAX.
- Every step pays for new forward metres, scaled by heading, lane, edge clearance and over-speed scores,
  minus costs for cutting corners and for steering oscillation.
- Track sections pay out when completed; a clean finished lap earns a completion bonus and a pace bonus.
- Guards reject impossible jumps, resets and off-road positions and mark the lap "dirty".
"""
import numpy as np
PI = np.pi
V_MAX = 2.8
PACE_BONUS_MAX = 150.0

BASIC_INPUT_KEYS = 'x y heading waypoints closest_waypoints progress steps track_width distance_from_center is_left_of_center all_wheels_on_track speed steering_angle'.split()
MARK14_SCORING_BEGIN = True


def smooth(value):
    value = np.clip(value,0,1)
    return value * value * (3 - 2 * value)


def blur(values):
    return sum(np.roll(values,i,axis=0)*(4-abs(i)) for i in range(-3,4))/16


def wrap(value):
    return (value + PI) % (2 * PI) - PI


def segments(points):
    points = np.asarray(points, dtype=float)
    points = points[np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1)>1e-6]
    delta = np.roll(points,-1,axis=0)-points
    spans = np.linalg.norm(delta,axis=1)
    arc = np.r_[0.,spans.cumsum()]
    return (points,delta,spans,arc),arc[-1]


def project(edges, x, y):
    points,delta,spans,arc = edges
    relative = np.array([x,y])-points
    fraction = np.clip(np.sum(relative*delta,1)/spans**2,0,1)
    residual = relative-delta*fraction[:,None]
    squared = np.sum(residual**2,1)
    index = int(np.argmin(squared))
    lateral = (delta[index,0]*residual[index,1]-delta[index,1]*residual[index,0])/spans[index]
    return squared[index],arc[index]+fraction[index]*spans[index],lateral,index,fraction[index]


class Geometry:
    def __init__(self, waypoints, width, inward_divisor=6):
        self.edges,self.length = segments(waypoints)
        if len(self.edges[0])<3 or self.length<2:
            raise ValueError()
        self.count = max(24,int(self.length/.1)+1)
        self.ds = self.length/self.count
        stations = np.arange(self.count)*self.ds
        center = np.column_stack([np.interp(stations,self.edges[3],np.r_[self.edges[0][:,axis],self.edges[0][0,axis]]) for axis in (0,1)])
        delta = np.roll(center,-2,axis=0)-np.roll(center,2,axis=0)
        heading = self.center_headings = np.arctan2(delta[:,1],delta[:,0])
        incoming = center-np.roll(center,6,axis=0)
        outgoing = np.roll(center,-6,axis=0)-center
        curve = np.arctan2(outgoing[:,1],outgoing[:,0])-np.arctan2(incoming[:,1],incoming[:,0])
        self.curvature = wrap(curve)/(6*self.ds)
        labels = np.where(abs(self.curvature)<.18,0,np.sign(self.curvature))
        for i in range(self.count):
            if labels[i]==0 and labels[i-1]==labels[(i+1)%self.count]:
                labels[i]=labels[i-1]
        starts = list(np.flatnonzero(labels!=np.roll(labels,1))) or [0]
        self.corners = []
        offsets = np.zeros(self.count)
        for start,end in zip(starts,starts[1:]+[starts[0]+self.count]):
            indices = np.arange(start,end)%self.count
            angle = sum(abs(self.curvature[indices]))*self.ds
            if not labels[start] or angle<PI/12:
                continue
            span = len(indices)*self.ds
            self.corners.append((start*self.ds,span,.6*span,labels[start],angle))
            phase = np.arange(len(indices))*self.ds/span
            triangle = np.where(phase<.6,phase/.6,(1-phase)/.4)
            offsets[indices] = labels[start]*width/inward_divisor*smooth(angle/1.2)*smooth(triangle)
        offsets = blur(offsets)
        self.line = blur(center+offsets[:,None]*np.column_stack((-np.sin(heading),np.cos(heading))))
        self.line_edges,_ = segments(self.line)
        delta = np.roll(self.line,-2,axis=0)-np.roll(self.line,2,axis=0)
        self.headings = np.arctan2(delta[:,1],delta[:,0])
        curve = np.roll(self.headings,-3)-np.roll(self.headings,3)
        curve = abs(wrap(curve))/(6*self.ds)
        limits = np.clip(np.sqrt(3.84/np.maximum(blur(curve),1e-6)),1.2,2.8)
        self.speeds = limits
        for j in range(41):
            future = np.roll(limits,-j)
            self.speeds = np.minimum(self.speeds,np.maximum(future,np.sqrt(future**2+3.24+12*j*self.ds)-1.8))
        if inward_divisor==6:
            baseline = Geometry(waypoints,width,4)
            self.speeds = np.minimum(self.speeds,baseline.speeds)
        boundaries = [0.,self.length]
        for index,corner in enumerate(self.corners):
            previous = self.corners[index-1]
            end = previous[0]+previous[1]
            gap = (corner[0]-end)%self.length
            if gap<=.35 and max(corner[4],previous[4])<=100*PI/180 and corner[3]!=previous[3]:
                continue
            boundaries.append((end+gap/2)%self.length)
        self.bounds = sorted(set(boundaries))
        weights = [sum(self.ds/self.speeds[(stations>=a)&(stations<b)]) for a,b in zip(self.bounds,self.bounds[1:])]
        self.weights = np.array(weights)/sum(weights)
        straight = smooth((.1-abs(self.curvature))/.05)
        fast_limits = limits+straight*(V_MAX-limits)
        self.fast_speeds = fast_limits.copy()
        for j in range(41):
            future = np.roll(fast_limits,-j)
            self.fast_speeds = np.minimum(self.fast_speeds,np.maximum(future,np.sqrt(future**2+3.24+12*j*self.ds)-1.8))
        self.fast_speeds = np.maximum(self.speeds,self.fast_speeds)
        if inward_divisor==6:
            self.fast_speeds = np.minimum(self.fast_speeds,baseline.fast_speeds)

    def target(self, x, y):
        _,_,lateral,index,fraction = project(self.line_edges,x,y)
        next_index = (index+1)%self.count
        return lateral,self.headings[index]+fraction*wrap(self.headings[next_index]-self.headings[index]),self.speeds[index]+fraction*(self.speeds[next_index]-self.speeds[index])

    def straight_target(self, x, y):
        _,_,_,index,fraction = project(self.line_edges,x,y)
        next_index = (index+1)%self.count
        return self.fast_speeds[index]+fraction*(self.fast_speeds[next_index]-self.fast_speeds[index])

    def guidance(self, station):
        position = (station%self.length)/self.ds
        index = int(position)%self.count
        fraction = position-int(position)
        curve = abs(self.curvature[np.arange(index-2,index+10)%self.count])
        left = smooth((.1-max(curve[:-1]))/.05)
        right = smooth((.1-max(curve[1:]))/.05)
        ahead = min(((corner[0]-station)%self.length for corner in self.corners),default=self.length)
        free = (left+fraction*(right-left))*smooth((ahead-1.5)/1.5)
        heading = self.headings[(index+4)%self.count]
        heading += smooth(fraction)*wrap(self.headings[(index+5)%self.count]-heading)
        return free,heading


class Reward:
    def __init__(self):
        self.geometry = None
        self.track_key = None
        self.reset()

    def reset(self):
        self.last = self.cache_key = self.cache = self.prior = None
        self.dirty = self.finished = False
        self.center = self.body = self.pace_cost = self.cuts = self.pace_reference = 0.
        self.covered = np.zeros(len(self.geometry.weights)) if self.geometry else []
        self.stats = np.zeros((len(self.covered),2))

    def reject(self, reason):
        self.dirty = True
        self.cache_key = self.cache = None
        self.prior = None
        return dict(reward=.001,guard=reason,dirty=True)

    def payout(self, mask):
        if self.dirty:
            return 0.
        metres,quality = self.stats.T
        coverage = np.minimum(metres/np.diff(self.geometry.bounds),1-self.covered)
        base = self.geometry.weights*coverage*quality/np.maximum(metres,1e-9)
        completion = sum(20*base[mask])
        self.covered[mask] += coverage[mask]
        self.stats[mask] = 0.
        return completion

    def remember(self, key, detail):
        self.cache_key,self.cache = key,dict(detail)
        return detail

    def explain(self, params):
        try:
            x,y,yaw,progress,step,width,distance,speed,steering = [float(params[key]) for key in ('x','y','heading','progress','steps','track_width','distance_from_center','speed','steering_angle')]
            points = tuple(map(tuple,params['waypoints']))
            wheels = params['all_wheels_on_track']
            if not np.isfinite(x+y+yaw+progress+step+width+distance+speed+steering+sum(sum(p) for p in points)) or not (step>=0 and step==int(step) and 0<=progress<=100.000001 and .1<=width<=5 and 0<=speed<=6 and 0<=distance<=10 and max(abs(x),abs(y))<=100 and abs(steering)<=90 and isinstance(wheels,bool)):
                return self.reject('invalid_input')
            if self.track_key != points:
                self.geometry = Geometry(points,width)
                self.track_key = points
                self.reset()
        except Exception:
            return self.reject('invalid_input')
        fingerprint = (x,y,yaw,progress,step,width,distance,speed,steering,wheels)
        if self.cache_key == fingerprint:
            return dict(self.cache)
        rolling = self.finished and progress<10
        if self.last and (step<self.last[0] or rolling or step<=2 and step==self.last[0] and self.dirty and wheels):
            self.reset()
        geometry = self.geometry
        _,station,lateral,_,_ = project(geometry.edges,x,y)
        station %= geometry.length
        clearance = width/2-abs(lateral)
        yaw = yaw*PI/180
        previous,self.last = self.last,(step,progress,x,y,station,speed)
        if previous is None:
            self.start = self.high = progress
            self.dirty = not (step<=2 or rolling) or progress>10
            detail = dict(reward=.001,guard='warmup',dirty=self.dirty)
            if not wheels and clearance<-.12 and width/2-distance<-.12:
                detail = self.reject('outside_estimated_road')
            return self.remember(fingerprint,detail)
        center = (station-previous[4]+geometry.length/2)%geometry.length-geometry.length/2
        body = np.hypot(x-previous[2],y-previous[3])
        native = (progress-previous[1])*geometry.length/100
        forward = max(0,progress-self.high)*geometry.length/100
        self.high = max(self.high,progress)
        tangent = geometry.center_headings[int(station/geometry.ds)%geometry.count]
        reason = ('steps' if step!=previous[0]+1 else 'reset' if progress<previous[1]-3 else 'spatial_gap' if max(body,abs(center),forward)>2.5 else 'progress_position_mismatch' if abs(center-native)>.5+body else 'backwards' if center<-.1 and abs(wrap(yaw-tangent))>=PI/2 else 'outside_estimated_road' if not wheels and clearance<-.12 and width/2-distance<-.12 else None)
        if reason:
            return self.remember(fingerprint,self.reject(reason))
        advance = min(forward,max(0,center),body)
        self.center += min(forward,max(0,center))
        self.body += min(body,max(0,center))
        line_error,heading,target = geometry.target(x,y)
        free,goal_heading = geometry.guidance(station)
        base_target = target
        fast_target = geometry.straight_target(x,y) if free>0 else base_target
        target += free*max(0,fast_target-base_target)
        band = max(0,abs(line_error)-.1)
        heading += free*wrap(goal_heading-heading)
        heading += np.clip(np.arctan2(-np.copysign(band,line_error),.8),-PI/9,PI/9)
        error = wrap(yaw-heading)
        absolute_heading = abs(error*180/PI)
        lane = .65+.35*np.exp(-.5*(band/(.35*width/2))**2)
        lane += free*(1-lane)
        inside = smooth(max(0,geometry.curvature[int(station/geometry.ds)%geometry.count]*lateral)/.018)
        edge_weight = smooth(max(0,clearance)/min(.17,.45*width/2))
        edge = .25+.75*edge_weight
        edge += inside*((.5+.5*edge_weight)-edge)
        heading_score = .2+.3*free+(.8-.3*free)*np.exp(-.5*(error/((30-20*free)*PI/180))**2)
        overspeed = np.exp(-.5*(max(0,speed-target-.15)/.25)**2)
        quality = heading_score*lane*edge*overspeed
        confidence = smooth((30-absolute_heading)/20)*smooth((clearance-.04)/.12)
        reduction = .15*free*smooth((abs(steering)-3)/7)*smooth((5-absolute_heading)/5)*smooth((clearance-.17)/.06)
        progress_bonus = (8-3*free)*advance*quality
        speed_bonus = (8+2*free)*advance*quality*confidence*min(min(speed,V_MAX)/target,1)**2*(1-reduction)
        cut_exposure = advance*inside*smooth((.12-clearance)/.16)
        self.cuts += cut_exposure
        cut_cost = 6*cut_exposure
        oscillation_cost = 0.
        if self.prior and min(clearance,self.prior[3])>=.17:
            oscillation_cost = .8*advance*min(free,self.prior[2])*smooth((10-absolute_heading)/5)*smooth((10-abs(self.prior[1]*180/PI))/5)*smooth((abs(steering-self.prior[0])-3)/12)
        self.prior = steering,error,free,clearance
        # This is a clock-free cost, not measured elapsed time.
        # Credit the previous command only up to the current safe target.
        self.pace_cost += advance/max(.1,min(previous[5],target,V_MAX))
        self.pace_reference += advance/max(target,.1)
        begin,end = previous[4],previous[4]+max(0,center)
        starts,ends = np.array(geometry.bounds[:-1]),np.array(geometry.bounds[1:])
        lengths = np.maximum(0,np.minimum(end,ends)-np.maximum(begin,starts))+np.maximum(0,np.minimum(end-geometry.length,ends)-np.maximum(begin-geometry.length,starts))
        fractions = lengths/max(center,1e-9)
        self.stats += fractions[:,None]*np.array([advance,advance*quality])
        mask = ((begin<ends)&(end>=ends)) | (end-geometry.length>=ends)
        section_completion = self.payout(mask)
        section_efficiency = 0.
        finish_completion = finish_efficiency = 0.
        if progress>=100 and not self.finished:
            self.finished = True
            section_completion += self.payout(np.ones(len(self.covered),dtype=bool))
            if not self.dirty and self.center>=.87*geometry.length and self.body>=.72*geometry.length:
                observed = 1-self.start/100
                finish_completion = 70*observed
                finish_efficiency = PACE_BONUS_MAX*observed*np.clip(3-2*self.pace_cost/max(self.pace_reference,1e-9),0,1)*np.exp(-.15*self.cuts)
        reward = max(.001,progress_bonus+speed_bonus-cut_cost-oscillation_cost)+section_completion+section_efficiency+finish_completion+finish_efficiency
        detail = dict(reward=reward,guard=None,dirty=self.dirty,progress_bonus=progress_bonus,speed_bonus=speed_bonus,cut_cost=cut_cost,oscillation_cost=oscillation_cost,section_completion=section_completion,section_efficiency=section_efficiency,finish_completion=finish_completion,finish_efficiency=finish_efficiency,pace_proxy_cost=self.pace_cost,pace_reference_cost=self.pace_reference,pace_cost_ratio=self.pace_cost/max(self.pace_reference,1e-9),target_speed=target,base_target_speed=base_target,straight_target_speed=fast_target,new_metres=advance,quality=quality,confidence=confidence,heading_error_degrees=error*180/PI,clearance_m=clearance,free_weight=free,overspeed_score=overspeed,straight_steering_reduction=reduction)
        return self.remember(fingerprint,detail)

    def __call__(self, params):
        return float(self.explain(params)['reward'])


_reward = Reward()


def reward_function(params):
    return _reward(params)
