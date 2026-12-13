-- Read-only CSV access for LuaLaTeX. No copied experimental datasets.
local M = {}
local cache = {}
local base = '../src/results/tables/'
local function fail(s) error('Presentation data: '..s, 2) end
local function parse(line)
  local fields, buf, quoted, i = {}, {}, false, 1
  while i <= #line do
    local c = line:sub(i,i)
    if c == '"' then
      if quoted and line:sub(i+1,i+1) == '"' then buf[#buf+1]='"'; i=i+1
      else quoted=not quoted end
    elseif c == ',' and not quoted then fields[#fields+1]=table.concat(buf); buf={}
    else buf[#buf+1]=c end
    i=i+1
  end
  if quoted then fail('unterminated quoted CSV field (multiline fields unsupported)') end
  fields[#fields+1]=table.concat(buf)
  return fields
end
local function load(name)
  if cache[name] then return cache[name] end
  if not name:match('^[%w_]+$') then fail('invalid table name '..name) end
  local f=io.open(base..name..'.csv','r'); if not f then fail('missing '..name..'.csv') end
  local line=f:read('*l'); if not line then fail('empty '..name) end
  local head=parse(line:gsub('\r$',''):gsub('^\239\187\191',''))
  local cols,rows={},{}
  for _,h in ipairs(head) do if cols[h] then fail(name..': duplicate column '..h) end; cols[h]=true end
  for l in f:lines() do
    l=l:gsub('\r$','')
    if l~='' then
      local vals=parse(l); if #vals~=#head then fail(name..': malformed row '..(#rows+2)) end
      local row={}; for j,h in ipairs(head) do row[h]=vals[j] end
      rows[#rows+1]=row
    end
  end
  f:close(); if #rows==0 then fail(name..': no records') end
  cache[name]={rows=rows,cols=cols}; return cache[name]
end
local function equal(a,b)
  if a==b then return true end
  local x,y=tonumber(a),tonumber(b); return x~=nil and y~=nil and x==y
end
local function select_rows(name,filter)
  local t=load(name); local criteria={}
  for term in filter:gmatch('[^;]+') do
    local k,v=term:match('^([^=]+)=(.*)$')
    if not k or not t.cols[k] then fail(name..': invalid filter '..term) end
    criteria[k]=v
  end
  local selected={}
  for _,r in ipairs(t.rows) do
    local ok=true; for k,v in pairs(criteria) do if not equal(r[k],v) then ok=false;break end end
    if ok then selected[#selected+1]=r end
  end
  if #selected==0 then fail(name..': no record for '..filter) end
  return selected,t.cols
end
local function numeric(v,context)
  local n=tonumber(v); if not n or n~=n or math.abs(n)==math.huge then fail(context..': invalid number '..tostring(v)) end
  return n
end
local function seed_set(rows, context)
  local ids={}; local n=0
  for _,r in ipairs(rows) do
    local id=numeric(r.seed,context); if ids[id] then fail(context..': duplicate seed '..id) end
    ids[id]=true;n=n+1
  end
  return ids,n
end
local function validate_group(name,filter,rows)
  local ids,n=seed_set(rows,name..' '..filter)
  local setting=rows[1].setting or 'stochastic'
  local alg=rows[1].algorithm
  if name=='deterministic_summary' or name=='stochastic_summary' or name=='risk_sensitivity_summary' or name=='lambda_sensitivity_summary' then
    local canonical=select_rows('final_greedy_evaluation_summary','config_source=canonical;setting='..setting..';algorithm='..alg)
    if #canonical~=1 then fail('ambiguous canonical seed count') end
    local expected=numeric(canonical[1].n_training_seeds,'canonical count')
    if n~=expected then fail(name..' '..filter..': expected '..expected..' seeds, got '..n) end
    -- Pipeline constructs core and sensitivity seeds as range(n).
    for i=0,expected-1 do if not ids[i] then fail(name..': missing expected seed '..i) end end
  end
  return n
end
local function value(name,filter,col,op)
  local rows,cols=select_rows(name,filter); if not cols[col] then fail(name..': missing column '..col) end
  local ctx=name..' ['..filter..'] '..col
  if op=='unique' then
    if #rows~=1 then fail(ctx..': ambiguous ('..#rows..' records)') end
    return numeric(rows[1][col],ctx)
  elseif op=='same' then
    local x=numeric(rows[1][col],ctx); for _,r in ipairs(rows) do if numeric(r[col],ctx)~=x then fail(ctx..': inconsistent configuration') end end; return x
  elseif op=='count' then return #rows
  elseif op=='seeds' then
    if not cols.seed then fail(ctx..': missing seed') end
    local _,n=seed_set(rows,ctx); return n
  elseif op=='mean' or op=='sd' then
    if not cols.seed then fail(ctx..': missing seed') end
    local n=validate_group(name,filter,rows); local sum=0
    for _,r in ipairs(rows) do sum=sum+numeric(r[col],ctx) end
    local mean=sum/n; if op=='mean' then return mean end
    if n<2 then return nil end
    local ss=0; for _,r in ipairs(rows) do ss=ss+(numeric(r[col],ctx)-mean)^2 end
    return math.sqrt(ss/(n-1))
  else fail('unknown operation '..op) end
end
local function fmt(n,style)
  if n==nil then return 'n/a' end
  local percent=style:sub(1,1)=='p'; if percent then n=n*100;style=style:sub(2) end
  local signed=style:sub(1,1)=='s'; if signed then style=style:sub(2) end
  local decimals=tonumber(style); if not decimals or decimals<0 or decimals>8 or decimals%1~=0 then fail('bad format '..style) end
  if math.abs(n)<0.5*10^(-decimals) then n=0 end
  if percent and (n<0 or n>100) then fail('rate outside [0,100]: '..n) end
  return string.format('%'..(signed and '+' or '')..'.'..decimals..'f',n)
end
function M.print(name,filter,col,op,style) tex.sprint(fmt(value(name,filter,col,op),style)) end
function M.diff(name,filter1,filter2,col,op,style) tex.sprint(fmt(value(name,filter1,col,op)-value(name,filter2,col,op),style)) end
function M.trunc(name,filter,style)
  local p=1-value(name,filter,'success_rate_last','mean')-value(name,filter,'failure_rate_last','mean')
  if math.abs(p)<1e-12 then p=0 end
  tex.sprint(fmt(p,style))
end
function M.distinct(name,filter,col,style)
  local rows,cols=select_rows(name,filter); if not cols[col] then fail('missing column '..col) end
  local seen,nums={},{}
  for _,r in ipairs(rows) do if r[col]~='' then local n=numeric(r[col],name..' '..col); if not seen[n] then seen[n]=true;nums[#nums+1]=n end end end
  if #nums==0 then fail('no numeric values for '..col) end
  table.sort(nums); local out={};for _,n in ipairs(nums) do out[#out+1]=fmt(n,style) end;tex.sprint(table.concat(out,', '))
end
function M.check_unique(name,keys)
  local t=load(name); local cols={};for k in keys:gmatch('[^;]+') do if not t.cols[k] then fail(name..': missing key '..k) end;cols[#cols+1]=k end
  local seen={};for _,r in ipairs(t.rows) do local p={};for _,k in ipairs(cols) do p[#p+1]=r[k] end;local id=table.concat(p,'\31');if seen[id] then fail(name..': duplicate key '..id) end;seen[id]=true end
end
function M.check()
  M.check_unique('deterministic_summary','setting;algorithm;seed')
  M.check_unique('stochastic_summary','setting;algorithm;seed')
  M.check_unique('risk_sensitivity_summary','cliff_reward;algorithm;seed')
  M.check_unique('lambda_sensitivity_summary','lambda;algorithm;seed')
  M.check_unique('final_greedy_evaluation_summary','config_source;setting;algorithm')
  M.check_unique('final_greedy_evaluation_raw','config_source;setting;algorithm;seed')
  M.check_unique('training_checkpoint_summary','setting;algorithm;checkpoint_episode')
  M.check_unique('seed_robustness_summary','setting;algorithm;n_seeds_used')
  M.check_unique('hyperparameter_validation_best_configs','algorithm')
  M.check_unique('hyperparameter_validation_summary','algorithm;candidate_id')
  M.check_unique('hyperparameter_validation_raw','algorithm;candidate_id;seed')
  local final=load('final_greedy_evaluation_summary')
  for _,r in ipairs(final.rows) do
    local k='config_source='..r.config_source..';setting='..r.setting..';algorithm='..r.algorithm
    local raw=select_rows('final_greedy_evaluation_raw',k)
    local _,n=seed_set(raw,k)
    if n~=numeric(r.n_training_seeds,k) then fail(k..': raw seed count mismatch') end
    for _,q in ipairs(raw) do
      for _,col in ipairs({'n_eval_episodes','n_train_episodes','alpha','gamma','eps_end','lambda','cliff_reward'}) do if not equal(q[col],r[col]) then fail(k..': raw configuration mismatch '..col) end end
    end
    local p=0;for _,col in ipairs({'eval_success_rate_mean','eval_failure_rate_mean','eval_truncation_rate_mean'}) do local x=numeric(r[col],k);if x<0 or x>1 then fail(k..': invalid rate') end;p=p+x end
    if math.abs(p-1)>1e-8 then fail(k..': outcome rates do not sum to one') end
  end
  -- Validate candidate metadata without silently accepting duplicate rows.
  for _,r in ipairs(load('hyperparameter_validation_summary').rows) do
    local k='algorithm='..r.algorithm..';candidate_id='..r.candidate_id
    local raw=select_rows('hyperparameter_validation_raw',k);local _,n=seed_set(raw,k)
    if n~=numeric(r.n_validation_seeds,k) then fail(k..': validation seed count mismatch') end
  end
end
return M
