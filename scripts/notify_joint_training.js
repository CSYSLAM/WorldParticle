// Run inside functions.exec, not Node. It waits for a local observer event and
// follows up in the SAME authorized task. No extra agent or task is created.
const directory = load('joint_training_monitor_directory') || '/home/oem/code/worldparticle/reports/contact_course_v294';
const shellQuote = value => "'" + value.replaceAll("'", "'\\''") + "'";
const run = async cmd => {
  let result = await tools.exec_command({cmd, workdir:'/home/oem/code/worldparticle', yield_time_ms:1000, max_output_tokens:3500});
  let output = result.output;
  while (result.session_id) {
    result = await tools.write_stdin({session_id:result.session_id, chars:'', yield_time_ms:55000, max_output_tokens:3500});
    output += result.output;
  }
  if (result.exit_code !== 0) throw new Error(output);
  return output;
};
const registration = JSON.parse(await run('cat ' + directory + '/monitor_notification_registration.json'));
const previous = JSON.parse(await run(".venv/bin/python -B -c 'import json,pathlib; p=pathlib.Path(" + JSON.stringify(directory+'/monitor_notification_receipt.json') + "); print(p.read_text() if p.exists() else \"null\")'"));
const after = previous ? previous.event_sequence : registration.after_event_sequence;
if (!Number.isInteger(after) || after < 0) throw new Error('Explicit event cursor required');
const limit = previous ? registration.later_health_check_interval_seconds : registration.initial_callback_after_seconds;
const began = Date.now();
let event = null;
while ((Date.now()-began)/1000 < limit) {
  const timeout = Math.max(1,Math.min(40,Math.ceil(limit-(Date.now()-began)/1000)));
  const plan = registration.plan_path || directory+'/plan_reviewed.json';
  const result = JSON.parse(await run('.venv/bin/python -B scripts/watch_joint_training.py --plan '+shellQuote(plan)+' --wait-event-after '+after+' --wait-timeout-seconds '+timeout));
  if (result.status !== 'NO_NEW_IMPORTANT_EVENT') { event = result; break; }
}
const current = JSON.parse(await run('cat '+directory+'/monitor_latest.json'));
const receipt = {observed_utc:new Date().toISOString(), state:'CALLBACK_DISPATCH_REQUESTED',
  thread_id:registration.thread_id, event_sequence:event ? event.sequence : after,
  event:event ? event.event : 'TIMED_HEALTH_REVIEW', completed_updates:current.completed_updates};
await run(".venv/bin/python -B -c 'import pathlib,sys; p=pathlib.Path("+JSON.stringify(directory+'/monitor_notification_receipt.json')+"); t=p.with_suffix(\".tmp\"); t.write_text(sys.argv[1]+\"\\n\"); t.replace(p)' "+shellQuote(JSON.stringify(receipt)));
const prompt = 'Automatic callback for the user-authorized continuous training monitoring task (same thread, no delegation). Event: '+receipt.event+'; completed updates: '+receipt.completed_updates+'. Read '+directory+'/monitor_latest.json and actual training logs, address any failure without skipping samples or resetting Adam, and report meaningful progress or fixed-validation loss. Keep monitoring until the requested converged model is selected. If still running, re-arm scripts/notify_joint_training.js in functions.exec (evaluate it in an async wrapper); it polls events and follows up here after at most10 minutes. Do not create a new agent/thread or message others. This is a monitoring wake-up, not evidence of convergence.';
if (prompt.length > 1000) throw new Error('Bounded same-task prompt required');
const response = await tools.mcp__codex_tui__send_message_to_thread({threadId:registration.thread_id,prompt});
for (const item of response.content || []) if (item.type === 'text') text(item.text);
