"""GTFS network utilities for RegionalModel (pandas/numpy only).

Constructs *consecutive* stop-to-stop edges; folds exact duplicate scheduled
services across GTFS trip IDs and calendar dates without losing weekday coverage.
The output intentionally uses seconds for Quetzal's link `time` and `headway`.
"""
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
import hashlib
import warnings
import zipfile

import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86400
GTFS_ROUTE_TYPES = {
    '0': 'tram', '1': 'metro', '2': 'rail', '3': 'bus', '4': 'ferry',
    '5': 'cable_tram', '6': 'gondola', '7': 'funicular',
    '11': 'bus', '12': 'monorail',
}


def _get_table(z, filename, columns=None, required=True):
    try:
        with z.open(filename) as fh:
            if columns is None:
                return pd.read_csv(fh, dtype=str, low_memory=False)
            return pd.read_csv(fh, dtype=str, usecols=lambda c: c in columns,
                               low_memory=False)
    except KeyError:
        if required:
            raise ValueError(f'GTFS archive is missing {filename}') from None
        return None


def read_gtfs(path):
    """Read only timetable, station, route and service fields needed for routing."""
    with zipfile.ZipFile(path) as z:
        tables = {
            'stops': _get_table(z, 'stops.txt',
                                {'stop_id', 'stop_lat', 'stop_lon', 'stop_name'}),
            'trips': _get_table(z, 'trips.txt',
                                {'trip_id', 'route_id', 'service_id', 'direction_id'}),
            'routes': _get_table(z, 'routes.txt', {'route_id', 'route_type'}),
            'stop_times': _get_table(z, 'stop_times.txt',
                                {'trip_id', 'stop_id', 'stop_sequence',
                                 'arrival_time', 'departure_time'}),
            'calendar': _get_table(z, 'calendar.txt', required=False),
            'calendar_dates': _get_table(z, 'calendar_dates.txt', required=False),
            'feed_info': _get_table(z, 'feed_info.txt', required=False),
        }
    if tables['calendar'] is None and tables['calendar_dates'] is None:
        raise ValueError('GTFS must provide calendar.txt or calendar_dates.txt')
    if not {'stop_id', 'stop_lat', 'stop_lon'} <= set(tables['stops'].columns):
        raise ValueError('Invalid GTFS stops.txt')
    if not {'trip_id', 'stop_sequence', 'stop_id', 'arrival_time',
            'departure_time'} <= set(tables['stop_times'].columns):
        raise ValueError('Invalid GTFS stop_times.txt')
    return tables


def _date(value):
    return datetime.strptime(str(value), '%Y%m%d').date()


def _service_calendar(tables):
    cal = tables['calendar']
    exceptions = tables['calendar_dates']
    if cal is not None:
        cal = cal.copy()
        cal['start_date'] = cal['start_date'].astype(str)
        cal['end_date'] = cal['end_date'].astype(str)
        for wd in ('monday', 'tuesday', 'wednesday', 'thursday', 'friday',
                   'saturday', 'sunday'):
            cal[wd] = pd.to_numeric(cal[wd], errors='coerce').fillna(0).astype(int)
    add, remove = defaultdict(set), defaultdict(set)
    if exceptions is not None:
        for date, service_id, ex in exceptions[['date', 'service_id',
                                               'exception_type']].itertuples(index=False,
                                                                           name=None):
            if ex == '1':
                add[date].add(service_id)
            elif ex == '2':
                remove[date].add(service_id)
    return cal, add, remove


def active_services_on(date, service_calendar):
    cal, add, remove = service_calendar
    if cal is not None:
        wd = _date(date).strftime('%A').lower()
        active = set(cal.loc[(cal['start_date'] <= date) &
                             (cal['end_date'] >= date) & (cal[wd] == 1),
                             'service_id'])
    else:
        active = set()
    return (active | add[date]) - remove[date]


def select_dates(tables, dates=None):
    """Find a representative active calendar week if dates aren't supplied.

    This scores the first 8 *complete* weeks by active trip volume so that an
    abnormal holiday week immediately after feed_start_date is not blindly used.
    No dates outside the feed's service coverage are invented.
    """
    schedule = _service_calendar(tables)
    trip_counts = tables['trips'].groupby('service_id').size().to_dict()
    cal, add, remove = schedule
    starts = []
    ends = []
    if cal is not None and len(cal):
        starts.append(min(cal.start_date))
        ends.append(max(cal.end_date))
    exdates = list(add) + list(remove)
    if exdates:
        starts.append(min(exdates))
        ends.append(max(exdates))
    fi = tables['feed_info']
    if fi is not None and len(fi) and 'feed_start_date' in fi.columns:
        if pd.notna(fi['feed_start_date'].iloc[0]):
            starts.append(fi['feed_start_date'].iloc[0])
    if fi is not None and len(fi) and 'feed_end_date' in fi.columns:
        if pd.notna(fi['feed_end_date'].iloc[0]):
            ends.append(fi['feed_end_date'].iloc[0])
    if not starts or not ends:
        raise ValueError('Cannot infer any service dates from GTFS calendar')
    begin, end = _date(min(starts)), _date(max(ends))
    if dates is not None:
        checked = sorted(set(str(d).replace('-', '') for d in dates))
        for date in checked:
            _date(date)
            if not (begin <= _date(date) <= end):
                raise ValueError(f'{date} outside feed calendar {begin} to {end}')
        if not any(active_services_on(d, schedule) for d in checked):
            raise ValueError(f'No active GTFS services on requested dates {checked}')
        return checked
    first_monday = begin + timedelta(days=(7 - begin.weekday()) % 7)
    weeks = []
    for i in range(8):
        monday = first_monday + timedelta(days=7*i)
        if monday + timedelta(days=6) > end:
            break
        week = [(monday + timedelta(days=j)).strftime('%Y%m%d') for j in range(7)]
        day_count = [sum(trip_counts.get(s, 0) for s in active_services_on(d, schedule))
                     for d in week]
        if min(day_count) > 0:
            weeks.append((sum(day_count), -i, week))
    if weeks:
        return max(weeks)[2]
    # Short feed or unusual calendar: choose the first seven days with service.
    active = []
    for k in range(min((end-begin).days+1, 180)):
        d = (begin + timedelta(days=k)).strftime('%Y%m%d')
        if active_services_on(d, schedule):
            active.append(d)
        if len(active) == 7:
            break
    if not active:
        raise ValueError('The feed has no active service dates')
    return active


def _seconds(series):
    """GTFS HH:MM:SS to seconds, preserving hours >= 24 and missing values."""
    # pandas handles 24:xx / 26:xx as Timedelta, not time-of-day.
    return pd.to_timedelta(series, errors='coerce').dt.total_seconds()


def _fill_and_unwrap(st):
    """Interpolate missing times and unwrap both valid 24+ and broken 00+ GTFS."""
    st = st.copy()
    st['arr_raw'] = _seconds(st['arrival_time'])
    st['dep_raw'] = _seconds(st['departure_time'])
    # Nonstandard GTFS: arrival 23:59 / departure 00:01 at *the same*
    # stop. This departure belongs to the next day, not the arrival.
    intra = (st['dep_raw'] - st['arr_raw']) < -12*3600
    st.loc[intra,'dep_raw'] += SECONDS_PER_DAY
    # Detect backwards jumps between consecutive known stops. Do not first
    # interpolate across a 23:xx -> 00:xx gap: that would invent noon service.
    anchor = st['dep_raw'].fillna(st['arr_raw'])
    prev_known = anchor.groupby(st['trip_id'],sort=False).ffill()
    prev_known = prev_known.groupby(st['trip_id'],sort=False).shift()
    reset = (anchor.notna() & ((anchor - prev_known) < -12*3600))
    offset = reset.groupby(st['trip_id'],sort=False).cumsum()*SECONDS_PER_DAY
    st['arr_raw'] += offset
    st['dep_raw'] += offset
    # If only arrival or departure exists, both are useful timepoints.
    if st[['arr_raw','dep_raw']].isna().any().any():
        st['arr_raw'] = st['arr_raw'].fillna(st['dep_raw'])
        st['dep_raw'] = st['dep_raw'].fillna(st['arr_raw'])
        for col in ('arr_raw','dep_raw'):
            st[col] = st.groupby('trip_id',sort=False)[col].transform(
                lambda s: s.interpolate(limit_direction='both'))
    return st

def prepare_links(tables, dates=None, valid_stop_ids=None, route_type_dict=None,
                  deduplicate=True, source_id='feed'):
    """Return (links, metadata) with one link per adjacent GTFS stop pair.

    - Raw seconds permit 24+ hour GTFS times, but dep_sec/arr_sec are normalised
      clock seconds for the weekday/time-window selection.
    - Identical trip schedules on different dates are represented once and
      carry `active_weekdays` and `service_dates` metadata.
    - Segments outside valid_stop_ids are discarded, and retained fragments
      are separate trips. No artificial link jumps over filtered-out stops.
    """
    dates = select_dates(tables, dates)
    schedule = _service_calendar(tables)
    svc_dates = defaultdict(set)
    for d in dates:
        for svc in active_services_on(d, schedule):
            svc_dates[svc].add(d)
    trips = tables['trips'].drop_duplicates('trip_id').copy()
    trips['service_dates'] = trips['service_id'].map(lambda x: tuple(sorted(svc_dates.get(x, ()))))
    trips = trips[trips['service_dates'].map(bool)].copy()
    if trips.empty:
        raise ValueError('No trips operate on the selected GTFS dates')
    routes = tables['routes'].drop_duplicates('route_id')
    rtypes = routes.set_index('route_id')['route_type']
    trips['route_type'] = trips['route_id'].map(rtypes)
    type_map = GTFS_ROUTE_TYPES.copy()
    if route_type_dict is not None:
        type_map.update({str(k): v for k, v in route_type_dict.items()})
    trips['route_type'] = trips['route_type'].map(lambda x: type_map.get(str(x), str(x)))

    st = tables['stop_times']
    st = st.loc[st['trip_id'].isin(trips['trip_id'])].copy()
    if valid_stop_ids is not None:
        valid = set(map(str, valid_stop_ids))
        relevant_trip_ids = st.loc[st['stop_id'].isin(valid), 'trip_id'].unique()
        st = st.loc[st['trip_id'].isin(relevant_trip_ids)].copy()
    if st.empty:
        raise ValueError('No GTFS stop_times occur in the selected region / dates')
    st['stop_sequence'] = pd.to_numeric(st['stop_sequence'], errors='coerce')
    st = st.dropna(subset=['stop_sequence'])
    st = st.drop_duplicates(['trip_id','stop_sequence'],keep='first')
    st.sort_values(['trip_id', 'stop_sequence'], kind='stable', inplace=True)
    st = _fill_and_unwrap(st)
    st['ordinal'] = st.groupby('trip_id', sort=False).cumcount()
    g = st.groupby('trip_id', sort=False)
    st['b'] = g['stop_id'].shift(-1)
    st['arr_next'] = g['arr_raw'].shift(-1)
    st['seq_next'] = g['stop_sequence'].shift(-1)
    edge = st.loc[st['b'].notna(), ['trip_id','stop_id','b','ordinal',
                                    'dep_raw','arr_next']].copy()
    edge.rename(columns={'stop_id':'a', 'arr_next':'arr_raw'}, inplace=True)
    edge = edge.merge(trips[['trip_id','route_id','route_type','service_dates']],
                      on='trip_id', validate='many_to_one')
    if valid_stop_ids is not None:
        edge = edge.loc[edge['a'].isin(valid) & edge['b'].isin(valid)].copy()
    edge['time'] = edge['arr_raw'] - edge['dep_raw']
    bad = (~np.isfinite(edge['time']) | (edge['time'] < 0))
    if bad.any():
        warnings.warn(f'Dropped {bad.sum():,} GTFS links with invalid/negative duration',
                      RuntimeWarning)
        edge = edge.loc[~bad].copy()
    # Drop self loops; split remaining segments if their stop continuity breaks.
    edge = edge.loc[edge['a'] != edge['b']].copy()
    if edge.empty:
        raise ValueError('No consecutive in-region GTFS links remain')
    edge.sort_values(['trip_id','ordinal'],kind='stable',inplace=True)
    grp = edge.groupby('trip_id',sort=False)
    prev_b = grp['b'].shift()
    prev_seq = grp['ordinal'].shift()
    split = (prev_b.notna() & ((edge['a'] != prev_b) |
                                   (edge['ordinal'] != prev_seq+1)))
    edge['_part'] = split.groupby(edge['trip_id'],sort=False).cumsum()
    edge['fragment'] = edge['trip_id'] + '_fragment_' + edge['_part'].astype(str)
    edge['link_sequence'] = edge.groupby('fragment',sort=False).cumcount()+1
    count_before = int(edge['fragment'].nunique())
    if deduplicate:
        # Vectorised 64-bit hash of each ordered segment, including its link
        # sequence. Group aggregates identify complete matching *timetables*,
        # not just matching routes/stop patterns. No O(trips) Python DataFrame
        # slicing, which is particularly expensive in multi-million-row feeds.
        edge['_hash'] = pd.util.hash_pandas_object(
            edge[['a','b','dep_raw','arr_raw','link_sequence']],
            index=False).to_numpy(dtype=np.uint64)
        signature = edge.groupby('fragment',sort=False).agg(
            route_id=('route_id','first'), route_type=('route_type','first'),
            hash_sum=('_hash','sum'), count=('a','size'),
            dates=('service_dates','first'))
        signature['_gid'] = signature.groupby(
            ['route_id','route_type','hash_sum','count'],
            sort=False,dropna=False).ngroup()
        gid = edge['fragment'].map(signature['_gid'])
        edge['canonical_id'] = source_id + '_trip_' + gid.astype(str).str.zfill(8)
        # Union the service days of exact copies before removing duplicates.
        merged_dates = signature.groupby('_gid')['dates'].agg(
            lambda rows: tuple(sorted(set(d for ds in rows for d in ds))))
        active = {f'{source_id}_trip_{int(k):08d}': ds
                  for k,ds in merged_dates.items()}
        edge = edge.drop_duplicates(['canonical_id','link_sequence'],keep='first').copy()
    else:
        edge['canonical_id'] = (source_id+'_trip_'+edge['fragment'])
        active = dict(zip(edge['canonical_id'], edge['service_dates']))
    edge['trip_id'] = edge['canonical_id']
    edge['service_dates'] = edge['trip_id'].map(active)
    edge['dep_day_offset'] = (edge['dep_raw']//SECONDS_PER_DAY).astype(int)
    edge['arr_day_offset'] = (edge['arr_raw']//SECONDS_PER_DAY).astype(int)
    edge['dep_sec'] = (edge['dep_raw']%SECONDS_PER_DAY).astype(int)
    edge['arr_sec'] = (edge['arr_raw']%SECONDS_PER_DAY).astype(int)

    # Daybreak handling: each link's departure and arrival may lie on different
    # calendar dates.  Keep the original raw times for positive durations.
    # Datetimes are calculated *after* deduplication to preserve all weekdays.
    week_cache = {}
    def weekdays(ds, shift):
        k = (ds, shift)
        if k not in week_cache:
            week_cache[k] = tuple(sorted({(_date(d)+timedelta(days=int(shift))).strftime('%a')
                                         for d in ds}))
        return week_cache[k]
    edge['active_weekdays'] = [weekdays(ds, k) for ds,k in
                               zip(edge['service_dates'], edge['dep_day_offset'])]
    # Keep representative date metadata for legacy consumers.
    first_dates = edge['service_dates'].map(lambda ds: _date(ds[0]))
    edge['dep_date'] = [(d+timedelta(days=int(k))).strftime('%Y%m%d')
                        for d,k in zip(first_dates,edge['dep_day_offset'])]
    edge['arr_date'] = [(d+timedelta(days=int(k))).strftime('%Y%m%d')
                        for d,k in zip(first_dates,edge['arr_day_offset'])]
    edge['dep_wd'] = pd.to_datetime(edge['dep_date'],format='%Y%m%d').dt.strftime('%a')
    edge['arr_wd'] = pd.to_datetime(edge['arr_date'],format='%Y%m%d').dt.strftime('%a')
    edge['daynumd'] = edge['dep_day_offset']
    edge['daynuma'] = edge['arr_day_offset']
    edge.drop(columns=['_part','fragment','_hash','canonical_id','ordinal'],
              errors='ignore',inplace=True)
    edge.reset_index(drop=True,inplace=True)
    meta = {
        'dates': dates,
        'trip_fragments_before_dedup': count_before,
        'trips_after_dedup': int(edge['trip_id'].nunique()),
        'links_after_dedup': len(edge),
        'overnight_links': int(((edge['dep_day_offset']>0) |
                                (edge['arr_day_offset']>0)).sum()),
        'bad_links_dropped': int(bad.sum()),
    }
    return edge, meta


def add_headways(links, max_waiting_time=1800):
    """Estimate Quetzal headways with seven vectorised weekday passes.

    This is deliberately subquadratic: departures are sorted and neighbouring
    headways are calculated by `groupby.diff`. No expanded 7x transit table or
    repeated scanning over all prior services. Values are in seconds.
    """
    df = links.copy()
    weekday_names = ('Mon','Tue','Wed','Thu','Fri','Sat','Sun')
    # Most rows repeat a small number of operating-day tuples. Factorize them
    # once, rather than doing 7 expensive Python tuple membership tests per row.
    tokens, unique_days = pd.factorize(df['active_weekdays'],sort=False)
    headway_arrays = []
    for weekday in weekday_names:
        valid_token = np.asarray([weekday in days for days in unique_days],dtype=bool)
        mask = valid_token[tokens]
        if not mask.any():
            df[f'headway_{weekday}'] = np.nan
            headway_arrays.append(df[f'headway_{weekday}'].to_numpy())
            continue
        day = df.loc[mask,['route_id','a','b','dep_sec']].copy()
        keys = ['route_id','a','b','dep_sec']
        unique = day.drop_duplicates(keys).sort_values(keys)
        grouped = unique.groupby(['route_id','a','b'],sort=False,dropna=False)['dep_sec']
        prev = grouped.diff()
        nxt = grouped.diff(-1).abs()
        # Bunched services are not a 1-second headway; use the larger
        # adjacent positive interval and impose a practical 1-minute floor.
        gap = pd.concat([prev,nxt],axis=1).max(axis=1)
        unique['gap'] = gap.fillna(2*max_waiting_time).clip(
            lower=60, upper=2*max_waiting_time)
        day = day.merge(unique[keys+['gap']],on=keys,how='left',sort=False,
                        validate='many_to_one')
        hw = pd.Series(np.nan,index=df.index,dtype=float)
        hw.loc[mask] = day['gap'].to_numpy()
        df[f'headway_{weekday}'] = hw
        headway_arrays.append(hw.to_numpy())
    with np.errstate(all='ignore'):
        stacked = np.column_stack(headway_arrays)
        counts = np.isfinite(stacked).sum(axis=1)
        sums = np.nansum(stacked,axis=1)
        df['headway'] = np.divide(sums,counts,out=np.full(len(df),2*max_waiting_time,dtype=float),
                                   where=counts>0)
    df['mean_headway'] = df['headway']/2
    return df

def select_weekday_links(links, weekday, start_time=0, end_time=86400):
    """Select links by *actual local departure day*, including overnight links."""
    mask = (links['dep_sec'] >= start_time) & (links['dep_sec'] < end_time)
    if 'active_weekdays' in links.columns:
        mask &= links['active_weekdays'].map(lambda ds: weekday in ds)
    else:
        mask &= links['dep_wd'].eq(weekday)
    result = links.loc[mask].copy()
    if f'headway_{weekday}' in result.columns:
        result['headway'] = result[f'headway_{weekday}'].fillna(result['headway'])
    # If only a subset of a trip runs in the time window, no invalid
    # in-vehicle transitions should be created across missing edge numbers.
    if 'dep_day_offset' in result.columns:
        result['trip_id'] = (result['trip_id'].astype(str) + '_clockshift_' +
                             result['dep_day_offset'].astype(str))
    result, _ = repair_integrity(result, None, drop_orphan_nodes=False)
    return result


def repair_integrity(links, nodes=None, drop_orphan_nodes=True):
    """Vectorised continuity repair; no quadratic per-trip scans.

    Isolated invalid links are removed; disconnected fragments are split into
    distinct trip IDs, and link_sequence is renumbered per contiguous fragment.
    A legitimate stop loop (A-B-C-A) is retained, not incorrectly dropped.
    """
    links = links.copy()
    if links.empty:
        return links, nodes
    links = links.dropna(subset=['a','b','trip_id','link_sequence'])
    if nodes is not None:
        valid = set(nodes.index)
        links = links.loc[links['a'].isin(valid) & links['b'].isin(valid)].copy()
    links = links.loc[links['a'] != links['b']].copy()
    links['link_sequence'] = pd.to_numeric(links['link_sequence'],errors='coerce')
    links = links.dropna(subset=['link_sequence'])
    links.sort_values(['trip_id','link_sequence'],kind='stable',inplace=True)
    links.drop_duplicates(['trip_id','link_sequence'],keep='first',inplace=True)
    g = links.groupby('trip_id',sort=False)
    prev_b = g['b'].shift()
    prev_seq = g['link_sequence'].shift()
    split = (prev_b.notna() & ((prev_b != links['a']) |
                                   ((links['link_sequence'] - prev_seq) != 1)))
    fragment_no = split.groupby(links['trip_id'],sort=False).cumsum()
    if split.any():
        base = links['trip_id'].astype(str)
        links['trip_id'] = base.where(fragment_no == 0,
                                      base + '_part' + fragment_no.astype(str))
    links['link_sequence'] = links.groupby('trip_id',sort=False).cumcount()+1
    if nodes is not None and drop_orphan_nodes:
        used = set(links['a']).union(links['b'])
        nodes = nodes.loc[nodes.index.isin(used)].copy()
    return links, nodes
