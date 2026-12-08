import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { Activity, ArrowDownUp, Ban, Boxes, Check, CircleAlert, Clock3, FileStack, Gauge, History, Play, RotateCcw, ShieldCheck, Zap } from 'lucide-react'
import { seedShards } from './domain'
import { createLab, labViews, revalidateAfterParamChange, runCancelScenario, runStepDriftScenario, targetSlots, type Lab } from './lab'
import { validateCapacity, type RunRecord } from './snapshot'

const areas = [
  { id: 'topology', label: '训练拓扑', icon: Boxes },
  { id: 'shards', label: '分片检查点', icon: FileStack },
  { id: 'schedule', label: '迁移调度', icon: ArrowDownUp },
  { id: 'restore', label: '恢复验证', icon: ShieldCheck },
  { id: 'records', label: '运行记录', icon: History },
  { id: 'compare', label: '性能对比', icon: Gauge },
]

const fmt = (step: number) => step.toLocaleString('en-US')

export function App() {
  const labRef = useRef<Lab | null>(null)
  if (labRef.current === null) labRef.current = createLab()
  const lab = labRef.current

  const [nodes, setNodes] = useState(4)
  const [partitioned, setPartitioned] = useState(true)
  const [active, setActive] = useState('topology')
  const [records, setRecords] = useState<RunRecord[]>(() => lab.log.records())

  // 修改参数（节点数 / 分片模式）后自动重新验证容量、状态摘要与恢复结论，
  // 每次重新验证都追加一条新运行记录，历史记录保持不变。
  const paramKey = `${nodes}|${partitioned}`
  const lastParamKey = useRef(paramKey)
  useEffect(() => {
    if (lastParamKey.current === paramKey) return
    lastParamKey.current = paramKey
    revalidateAfterParamChange(lab, nodes, partitioned)
    setRecords(lab.log.records())
  }, [paramKey, lab, nodes, partitioned])

  const slots = useMemo(() => targetSlots(nodes, partitioned), [nodes, partitioned])
  const capacity = useMemo(() => validateCapacity(slots), [slots])
  const views = labViews(lab)
  const { state, recovery, summary } = views
  const frozenStep = state.frozenStep // 清单、训练状态、恢复验证共用同一冻结步号
  const latest = records[records.length - 1]

  function handleStepDrift() {
    runStepDriftScenario(lab, nodes, partitioned)
    setRecords(lab.log.records())
  }

  function handleCancel() {
    runCancelScenario(lab, nodes, partitioned)
    setRecords(lab.log.records())
  }

  function handleRevalidate() {
    revalidateAfterParamChange(lab, nodes, partitioned)
    setRecords(lab.log.records())
  }

  function handleReset() {
    labRef.current = createLab()
    lastParamKey.current = '4|true'
    setNodes(4)
    setPartitioned(true)
    setRecords(labRef.current.log.records())
  }

  const phases = [
    { title: '冻结训练步', sub: `step ${fmt(frozenStep)} 已固定`, done: true },
    { title: '写入临时分片', sub: `${lab.committed.shards.length} 个分片已确认`, done: true },
    { title: '提交目标拓扑', sub: latest ? latest.targetTopologyVersion : '等待目标节点就绪', done: records.length > 0 },
    { title: '恢复并校验', sub: `tensor / state / step @ ${fmt(frozenStep)}`, done: recovery.ok },
  ]

  return <main className="shell">
    <header className="topbar">
      <a className="brand" href="#"><span className="brand-mark"><Activity size={18} /></span><span>Checkpoint Transfer Lab<small>TRAINING SYSTEMS / MIGRATION</small></span></a>
      <div className="top-meta"><span className="live-dot" />模拟集群在线 <span className="divider" /> run-0248 <button className="avatar">ML</button></div>
    </header>
    <div className="layout">
      <aside className="rail">
        <div className="rail-title">工作区</div>
        <nav>{areas.map(({ id, label, icon: Icon }) => <button key={id} className={active === id ? 'nav-item selected' : 'nav-item'} onClick={() => { setActive(id); document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'center' }) }}><Icon size={17} />{label}{id === 'restore' && recovery.ok && <Check className="nav-check" size={15} />}</button>)}</nav>
        <div className="rail-bottom"><div className="rail-title">当前任务</div><div className="task-card"><span className="task-status">RUNNING</span><b>decoder-v4 / 18B</b><small>冻结步 {fmt(frozenStep)} · 实时步 {fmt(state.liveStep)}</small><small>optimizer AdamW · global batch 512</small></div><button className="rail-link" onClick={handleReset}><RotateCcw size={14} />重置实验</button></div>
      </aside>
      <section className="work-area">
        <div className="page-head"><div><div className="crumb">TRAINING / ELASTICITY / RUN-0248</div><h1>弹性检查点迁移</h1><p>快照在冻结逻辑时点生成；训练步前进或取消都不会污染迁移计划。</p></div><button className="primary" onClick={handleStepDrift}><Play size={15} fill="currentColor" />运行迁移</button></div>
        <div className="metrics">
          <div className="metric"><span>检查点总量</span><b>{summary.totalGB}<i> GB</i></b><small>Tensor {summary.tensorGB} GB · Optimizer {summary.optimizerGB} GB</small></div>
          <div className="metric"><span>最近运行</span><b className="metric-word">{latest ? latest.scenario : '待执行'}</b><small>{latest ? `${latest.runId} · 已确认 ${latest.confirmedShards.length}/${summary.shardCount} 分片` : '—'}</small></div>
          <div className="metric"><span>恢复一致性</span><b>{recovery.checked ? Math.round(recovery.matched / recovery.checked * 100) : 0}%<i> 验证</i></b><small>tensor + optimizer + step @ {fmt(frozenStep)}</small></div>
          <div className="metric"><span>预计停顿</span><b>2.8<i> min</i></b><small>跨节点传输 / 估算</small></div>
        </div>
        <div className="content-grid">
          <article id="topology" className="panel topology-panel">
            <div className="panel-head"><div><h2>拓扑与分片映射</h2><p>节点数改变后，查看目标布局与容量边界。</p></div><div className="tag-group"><span className={capacity.ok ? 'tag' : 'tag tag-red'}>{capacity.ok ? '容量校验通过' : '容量超限'}</span><span className="tag">{partitioned ? 'PARAMETER SHARDING' : 'REPLICATED'}</span></div></div>
            <div className="controls"><label className="toggle-row">参数分片<input type="checkbox" checked={partitioned} onChange={(event) => setPartitioned(event.target.checked)} /><span className="switch" /></label><div className="stepper"><span>工作节点</span><button aria-label="减少节点" onClick={() => setNodes((value) => Math.max(2, value - 1))}>−</button><b>{nodes}</b><button aria-label="增加节点" onClick={() => setNodes((value) => Math.min(8, value + 1))}>+</button></div></div>
            <div id="shards" className="node-grid">{slots.map((slot) => {
              const assigned = seedShards.filter((shard) => slot.shards.includes(shard.id))
              const used = assigned.reduce((sum, shard) => sum + shard.bytes + shard.optimizerBytes, 0)
              const over = used > slot.capacity
              return <div className="node" key={slot.id}><div className="node-head"><span><i className="node-dot" />{slot.id}</span><small className={over ? 'capacity-bad' : ''}>{used}/{slot.capacity} GB</small></div><div className="capacity"><span className={over ? 'over' : ''} style={{ width: `${Math.min(100, used / slot.capacity * 100)}%` }} /></div><div className="shard-list">{assigned.length ? assigned.map((shard) => <div className="shard" key={shard.id}><b>{shard.id}</b><span>{shard.bytes} GB weights</span><span>{shard.optimizerBytes} GB state</span></div>) : <div className="empty-node">空闲节点，可接收迁移分片</div>}</div></div>
            })}</div>
            <div className="legend"><span><i className="legend-a" />张量权重</span><span><i className="legend-b" />优化器状态</span><span className="hint">修改参数后自动追加重新验证记录</span></div>
          </article>
          <article id="schedule" className="panel schedule-panel">
            <div className="panel-head"><div><h2>迁移检查点</h2><p>参数、优化器状态与全局步取自同一逻辑时点。</p></div><span className="tag tag-orange">FROZEN @ {fmt(frozenStep)}</span></div>
            <ol className="steps">{phases.map((item, index) => <li key={item.title} className={item.done ? 'done' : index === 2 ? 'current' : ''}><span className="step-icon">{item.done ? <Check size={13} /> : index + 1}</span><div><b>{item.title}</b><small>{item.sub}</small></div><time>{index < 2 ? '09:41:0' + (3 + index * 5) : '—'}</time></li>)}</ol>
            <div className="checkpoint"><div><FileStack size={17} /><b>checkpoint-{frozenStep}</b></div><small>{lab.committed.shards.length} shards · {summary.totalGB} GB · crc verified · digest {lab.committed.digest}</small></div>
            <div className="btn-row">
              <button className="ghost-button" onClick={handleStepDrift}><Zap size={13} />模拟步进冲突</button>
              <button className="ghost-button danger" onClick={handleCancel}><Ban size={13} />模拟取消</button>
            </div>
            <div className="notice"><CircleAlert size={16} /><span>生成中途训练步前进时，快照仍只含冻结步状态，混入新状态的写入会被拒绝；已取消快照不进入迁移计划。</span></div>
          </article>
          <article id="restore" className="panel table-panel"><div className="panel-head"><div><h2>分片恢复验证</h2><p>源分片与目标分片逐项比较校验摘要，全局步固定为 {fmt(frozenStep)}。</p></div><button className="text-button" onClick={handleRevalidate}>重新验证</button></div><div className="table-wrap"><table><thead><tr><th>Shard</th><th>Tensor digest</th><th>Optimizer</th><th>Global step</th><th>状态</th></tr></thead><tbody>{recovery.rows.map((row) => <tr key={row.shardId}><td>{row.shardId}</td><td className="mono">{row.expectedTensor} → {row.actualTensor}</td><td>{row.optimizerOk ? 'MATCH' : 'MISMATCH'}</td><td>{fmt(row.step)}</td><td><span className={row.ok ? 'status-ok' : 'status-bad'}>{row.ok ? '一致' : '不一致'}</span></td></tr>)}</tbody></table></div></article>
          <article id="records" className="panel table-panel records-panel"><div className="panel-head"><div><h2>运行记录</h2><p>只追加：每次运行的拓扑版本、输入检查点摘要、已确认分片与失败阶段都保留，历史运行不被覆盖。</p></div><span className="muted-label"><History size={14} /> {records.length} RUNS</span></div><div className="table-wrap"><table><thead><tr><th>Run</th><th>场景</th><th>冻结步</th><th>拓扑 源 → 目标</th><th>输入检查点</th><th>已确认分片</th><th>失败阶段</th><th>容量</th><th>恢复</th></tr></thead><tbody>{records.map((record) => <Fragment key={record.runId}>
            <tr>
              <td className="mono">{record.runId}</td>
              <td>{record.scenario}</td>
              <td className="mono">{fmt(record.frozenStep)}</td>
              <td className="mono topo-cell">{record.sourceTopologyVersion} → {record.targetTopologyVersion}</td>
              <td className="mono">{record.inputCheckpointDigest || '—'}</td>
              <td className="mono">{record.confirmedShards.length ? record.confirmedShards.join(' ') : '—'}</td>
              <td>{record.failedPhases.length ? <span className="status-bad">{record.failedPhases.length} 项</span> : '—'}</td>
              <td>{record.capacity ? <span className={record.capacity.ok ? 'capacity-ok' : 'capacity-bad'}>{record.capacity.ok ? '通过' : '超限'}</span> : '—'}</td>
              <td className="mono">{record.recovery ? `${record.recovery.matched}/${record.recovery.checked} @ ${fmt(record.recovery.step)}` : '—'}</td>
            </tr>
            {(record.notes.length > 0 || record.failedPhases.length > 0 || record.cancelledSnapshots.length > 0) && <tr className="notes-row"><td colSpan={9}>
              {record.cancelledSnapshots.length > 0 && <div>已取消快照：{record.cancelledSnapshots.join(', ')}（未进入迁移计划）</div>}
              {record.failedPhases.map((phase) => <div key={phase}>失败阶段：{phase}</div>)}
              {record.notes.map((note) => <div key={note}>{note}</div>)}
            </td></tr>}
          </Fragment>)}</tbody></table></div></article>
          <article id="compare" className="panel perf-panel"><div className="panel-head"><div><h2>迁移耗时估计</h2><p>基于分片字节数和链路带宽的模型值</p></div><span className="muted-label"><Clock3 size={14} /> MODEL</span></div><div className="bars">{['冻结', '打包', '传输', '恢复'].map((label, index) => <div className="bar-row" key={label}><span>{label}</span><div><i style={{ width: `${[22, 42, 78, 35][index]}%` }} /></div><b>{[8, 21, 47, 18][index]}s</b></div>)}</div><div className="perf-foot">目标节点 {nodes} 个 <span>·</span> 分片 {partitioned ? 6 : 1} 组 <span>·</span> 链路 7.2 GB/s</div></article>
        </div>
        <footer><span>Simulation model · tensor and optimizer digests are deterministic sample data.</span><span>local experiment / {records.length} 条运行记录</span></footer>
      </section>
    </div>
  </main>
}
