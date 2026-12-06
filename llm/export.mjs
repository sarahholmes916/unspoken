export function interactionRows(data) {
  const a=data.adaptive;
  return [
    {record_type:'session',schema_version:data.schema_version,exported_at:data.exported_at,calibration:a?{profile_id:a.profile_id,version:a.version,thresholds:a.thresholds,original:a.original,options:a.options,mappings:a.mappings}:null},
    ...data.turns.map(t=>({record_type:'turn',...t})),
    ...(data.event_lifecycle??[]).map(e=>({record_type:'event_lifecycle',...e})),
    ...data.events.map(e=>({record_type:'interaction_event',...e})),
    ...(a?.feedback??[]).map(f=>({record_type:'feedback',...f})),
    ...(a?.samples??[]).map(s=>({record_type:'training_sample',...s})),
    ...(a?.audit??[]).map(e=>({record_type:'calibration_event',...e})),
    ...(a?.archives??[]).map(p=>({record_type:'archived_calibration',...p})),
  ];
}
