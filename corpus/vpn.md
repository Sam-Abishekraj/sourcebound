# VPN

## Default mode

The company VPN uses split tunnel by default. Only traffic to internal hosts goes through the tunnel. General web browsing stays on the local network.

## Production access

Access to production networks requires full tunnel mode. Switch to full tunnel in the VPN client before you open a production host. A split tunnel session is refused by the production bastion.

## MFA

Every VPN session requires a second factor. Approve the prompt on the authenticator app. SMS codes are not accepted. A new laptop cannot connect until the device certificate is installed.

## Failure

If the VPN drops twice in 10 minutes, wait 5 minutes before trying again. Repeated reconnects during an incident page the network on-call. Report a drop that lasts more than 15 minutes to the helpdesk.
