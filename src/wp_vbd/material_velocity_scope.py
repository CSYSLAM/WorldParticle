"""Restrict optional material fields while retaining the validated prior."""
import torch


class MaterialTerminalScope:
    """Fit endpoint velocities; freeze every learned displacement function."""
    def __init__(self,model):
        branch=model.direct_response.surface_additive
        adapter=branch.coupled_free_adapter
        if adapter is None or adapter.terminal_normal_output is None or adapter.terminal_tangent_output is None:
            raise ValueError('Initialize the separate material terminal readout before fitting')
        self.heads=(adapter.terminal_normal_output,adapter.terminal_tangent_output)
        self.output_parameters=[p for head in self.heads for p in head.parameters()]
        self.reference=[{k:v.detach().clone() for k,v in head.state_dict().items()} for head in self.heads]
        prefixes=tuple('direct_response.surface_additive.coupled_free_adapter.'+name+'.'
                       for name in ('terminal_normal_output','terminal_tangent_output'))
        for name,p in model.named_parameters():p.requires_grad_(name.startswith(prefixes))
        self.hooks=[]
        for head in self.heads:
            for p in head.parameters():
                mask=torch.zeros_like(p);mask[:10]=1
                self.hooks.append(p.register_hook(lambda gradient,mask=mask:gradient*mask))
        self.effective_parameters=sum(10*(head.in_features+1) for head in self.heads)

    def check(self):
        for head,reference in zip(self.heads,self.reference):
            for name,value in head.state_dict().items():
                if not torch.equal(value[10:],reference[name][10:]):
                    raise AssertionError('Unused terminal rows changed: '+name)


class MaterialVelocityScope:
    def __init__(self, model, *, quadrature=False, quadrature_only=False, normal_quadrature_only=False, normal_fields_only=False, free_frame_only=False, tangent_only=False, train_conditioning=False):
        branch = model.direct_response.surface_additive
        if branch.coupled_free_adapter is not None and branch.coupled_free_adapter.terminal_normal_output is not None:
            raise ValueError('An active separate terminal readout requires the terminal-only scope')
        independent=branch.independent_material_residual
        if tangent_only and (not free_frame_only or train_conditioning):
            raise ValueError('Tangent-only fitting must retain the entire normal law and conditioning')
        tangent=branch.coupled_free_adapter.tangent_output if branch.coupled_free_adapter is not None else None
        if free_frame_only:
            if tangent is None or normal_fields_only or normal_quadrature_only or quadrature or quadrature_only:
                raise ValueError('Free-frame fitting requires both independent orthogonal heads and one scope')
            normal_fields_only=True
        elif tangent is not None:
            raise ValueError('An active tangent complement requires the coherent free-frame fitting scope')
        if not branch.coupled_adapter_integrated and not independent:
            raise ValueError('Velocity-only fitting requires the integrated material adapter')
        self.head = branch.coupled_free_adapter.output
        self.output_parameters=([] if tangent_only else list(self.head.parameters()))+(list(tangent.parameters()) if free_frame_only else [])
        if normal_fields_only:
            if normal_quadrature_only or not independent or not branch.independent_normal_projection:
                raise ValueError('Normal fields require the projected independent law and a single output scope')
            quadrature=True
        if normal_quadrature_only:
            if not independent or quadrature:
                raise ValueError('Normal quadrature fitting requires the independent residual and frozen velocity')
            quadrature_only=True
        if (quadrature or quadrature_only) and not (branch.coupled_material_quadrature or independent):
            raise ValueError('Material field fitting requires the explicit bounded quadrature mode')
        self.allowed_rows=torch.zeros(21,device=self.head.weight.device,dtype=torch.bool)
        self.allowed_rows[:10]=not quadrature_only
        if quadrature or quadrature_only:self.allowed_rows[11:]=True
        if tangent_only:self.allowed_rows.zero_()
        self.reference = {key: value.detach().clone() for key, value in self.head.state_dict().items()}
        if normal_quadrature_only:
            # The final two directions are n(n.g) and n(n.anchor). Other
            # quadrature rows must be zero: their shared radial bound would
            # otherwise change an existing tangent field when a normal
            # coefficient changes. Conditioning remains frozen below.
            if any(bool(value[11:19].count_nonzero()) for value in self.reference.values()):
                raise ValueError('Start normal-only fitting without an existing non-normal quadrature field')
            self.allowed_rows.zero_();self.allowed_rows[19:21]=True
        if train_conditioning:
            if not (normal_quadrature_only or normal_fields_only):
                raise ValueError('Conditioning adaptation requires the restricted normal-only output')
            if any(bool(value[~self.allowed_rows].count_nonzero()) for value in self.reference.values()):
                raise ValueError('Conditioning changes require all inactive output rows to remain identically zero')
        for name, parameter in model.named_parameters():
            prefix=('direct_response.surface_additive.coupled_free_adapter.' if train_conditioning else
                    'direct_response.surface_additive.coupled_free_adapter.output.')
            parameter.requires_grad_((not tangent_only and name.startswith(prefix)) or (free_frame_only and
                name.startswith('direct_response.surface_additive.coupled_free_adapter.tangent_output.')))
        self.hooks = []
        for parameter in self.head.parameters():
            if not parameter.requires_grad:continue
            mask = torch.zeros_like(parameter)
            mask[self.allowed_rows] = 1
            self.hooks.append(parameter.register_hook(lambda gradient, mask=mask: gradient*mask))
        self.effective_parameters = int(self.allowed_rows.sum())*(self.head.in_features+1)
        if free_frame_only and not train_conditioning:
            self.effective_parameters+=sum(p.numel() for p in tangent.parameters())
        if train_conditioning:
            self.effective_parameters+=sum(p.numel() for n,p in model.named_parameters()
                if p.requires_grad and not n.startswith('direct_response.surface_additive.coupled_free_adapter.output.'))

    def check(self):
        for key, value in self.head.state_dict().items():
            if not torch.equal(value[~self.allowed_rows], self.reference[key][~self.allowed_rows]):
                raise AssertionError('Frozen material contact/integration row changed: '+key)


class ContactFractionScope:
    """Learn only Gamma's tangent fraction; keep its features and normal law exact."""
    def __init__(self,model):
        branch=model.direct_response.surface_additive
        if branch.coupled_contact_adapter is None or not branch.coupled_contact_port_solve:
            raise ValueError('Separate weighted contact conditioner required')
        self.head=branch.coupled_contact_adapter.output
        self.reference={key:value.detach().clone() for key,value in self.head.state_dict().items()}
        self.hooks=[]
        for parameter in self.head.parameters():
            parameter.requires_grad_(True)
            mask=torch.zeros_like(parameter);mask[10]=1
            self.hooks.append(parameter.register_hook(lambda gradient,mask=mask:gradient*mask))
        self.parameters=list(self.head.parameters())
        self.effective_parameters=self.head.in_features+1

    def check(self):
        for key,value in self.head.state_dict().items():
            frozen=torch.ones(value.shape[0],device=value.device,dtype=torch.bool);frozen[10]=False
            if not torch.equal(value[frozen],self.reference[key][frozen]):
                raise AssertionError('Frozen Gamma normal/unused row changed: '+key)
